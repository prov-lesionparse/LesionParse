import math
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from dynamic_network_architectures.building_blocks.residual_encoders import ResidualEncoder
from dynamic_network_architectures.building_blocks.simple_conv_blocks import StackedConvBlocks
from torch import nn
from transformers import Qwen3VLTextConfig, Qwen3VLTextModel


class QuestionGates(nn.Module):
    """Reweights feature maps by how strongly each location attends to the question.

    The gate is a softmax over all locations of one map, scaled by their number so that it
    averages to one: it shifts emphasis within the window and leaves a uniform map unchanged.
    """

    def __init__(self, channels: List[int], question_dim: int, width: int) -> None:
        super().__init__()
        self.query = nn.Linear(question_dim, width, bias=False)
        self.keys = nn.ModuleList(nn.Linear(c, width, bias=False) for c in channels)
        self.position = nn.Linear(3, width, bias=False)

    def forward(self, features: List[torch.Tensor], question: torch.Tensor) -> List[torch.Tensor]:
        query = self.query(F.layer_norm(question.float(), question.shape))
        gated = []
        for feature, to_key in zip(features, self.keys):
            grid = feature.shape[2:]
            axes = [(torch.arange(n, device=feature.device) + 0.5) * (2 / n) - 1 for n in grid]
            centers = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).flatten(0, 2)
            tokens = F.layer_norm(feature.flatten(2).transpose(1, 2).float(), feature.shape[1:2])
            keys = to_key(tokens) + self.position(centers)
            with torch.autocast(feature.device.type, enabled=False):
                scores = keys.float() @ query.float() / math.sqrt(len(query))
                gate = scores.softmax(-1) * scores.shape[-1]
            gated.append(feature * gate.view(-1, 1, *grid).to(feature.dtype))
        return gated


class VisualAdapter(nn.Module):
    """Turns the three gated feature maps into a grid of visual tokens for the text decoder."""

    def __init__(self, in_channels: int, dim: int, grid: List[int]) -> None:
        super().__init__()
        self.grid = grid
        self.conv = nn.Conv3d(in_channels, dim, 1, bias=False)
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, fine: torch.Tensor, middle: torch.Tensor, coarse: torch.Tensor) -> torch.Tensor:
        # Bring all three maps to the middle grid: fold 2x2x2 cells of the fine map into channels
        # and repeat every coarse cell.
        b, c, d, h, w = fine.shape
        fine = fine.reshape(b, c, d // 2, 2, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 7, 2, 4, 6)
        fine = fine.reshape(b, 8 * c, d // 2, h // 2, w // 2)
        coarse = F.interpolate(coarse, scale_factor=2, mode="nearest")
        x = F.adaptive_avg_pool3d(torch.cat((middle, fine, coarse), 1), self.grid)
        return self.mlp(self.norm(self.conv(x).flatten(2).transpose(1, 2)))


class SegAdapter(nn.Module):
    """Maps the hidden state of the [SEG] token to the mask query."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm_in, self.proj_in = nn.LayerNorm(dim), nn.Linear(dim, dim)
        self.norm_mid, self.linear_mid = nn.LayerNorm(dim), nn.Linear(dim, dim)
        self.norm_out, self.proj_out = nn.LayerNorm(dim), nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj_in(self.norm_in(x))
        x = x + self.linear_mid(F.gelu(self.norm_mid(x)))
        return self.proj_out(F.gelu(self.norm_out(x)))


class MaskDecoder(nn.Module):
    """U-Net decoder that is steered by the mask query.

    After every stage the features are correlated with a set of query vectors, and the resulting
    maps are appended as extra channels. The last stage correlates with a single vector, which
    gives the mask logits.
    """

    def __init__(self, channels: List[int], query_heads: int, block: dict) -> None:
        super().__init__()
        self.upsample, self.stages = nn.ModuleList(), nn.ModuleList()
        below = channels[-1]
        for width in channels[-2::-1]:
            self.upsample.append(nn.ConvTranspose3d(below, width, 2, 2))
            self.stages.append(StackedConvBlocks(1, nn.Conv3d, 2 * width, width, 3, 1, **block))
            below = width + query_heads

    def forward(self, features: List[torch.Tensor], queries: List[torch.Tensor]) -> torch.Tensor:
        x = features[-1]
        for stage in range(len(self.stages)):
            x = self.stages[stage](torch.cat((self.upsample[stage](x), features[-stage - 2]), 1))
            query = queries[-stage - 1]
            if stage < len(self.stages) - 1:
                x = torch.cat((x, torch.einsum("bcxyz,bhc->bhxyz", x, query.view(len(x), -1, x.shape[1]))), 1)
        return torch.einsum("bcxyz,bc->bxyz", x, query)


class LesionParseNetwork(nn.Module):
    """Answers a request about a CT window in text and segments what the answer refers to.

    The question gates the image features, the text decoder reads the gated features and writes
    an answer that ends with [SEG], and the hidden state of [SEG] queries the mask decoder.

    Args:
        channels: Feature channels of the encoder stages.
        blocks: Residual blocks per encoder stage.
        gate_width: Width of the question-to-image attention.
        visual_grid: Grid of visual tokens given to the text decoder.
        query_heads: Query vectors per decoder stage.
        seg_token: Token id of [SEG].
        end_tokens: Token ids that end an answer.
        text_decoder: Configuration of the Qwen3-VL text decoder.
    """

    def __init__(self, channels: List[int], blocks: List[int], gate_width: int, visual_grid: List[int],
                 query_heads: int, seg_token: int, end_tokens: List[int], text_decoder: dict) -> None:
        super().__init__()
        self.visual_grid, self.seg_token, self.end_tokens = visual_grid, seg_token, end_tokens
        block = dict(conv_bias=True, norm_op=nn.InstanceNorm3d, norm_op_kwargs={"eps": 1e-5, "affine": True},
                     nonlin=nn.LeakyReLU, nonlin_kwargs={"inplace": True})
        self.encoder = ResidualEncoder(1, len(channels), channels, nn.Conv3d, 3, [1] + [2] * (len(channels) - 1),
                                       blocks, return_skips=True, **block)
        self.text_decoder = Qwen3VLTextModel._from_config(Qwen3VLTextConfig(**text_decoder), dtype=torch.bfloat16)
        dim = self.text_decoder.config.hidden_size
        self.question_gates = QuestionGates(channels[-3:], dim, gate_width)
        self.visual_adapter = VisualAdapter(8 * channels[-3] + channels[-2] + channels[-1], dim, visual_grid)
        self.seg_adapter = SegAdapter(dim)
        self.query_projections = nn.ModuleList(
            nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, width * (query_heads if stage else 1)))
            for stage, width in enumerate(channels[:-1])
        )
        self.decoder = MaskDecoder(channels, query_heads, block)

    def read_question(self, tokens: torch.Tensor) -> torch.Tensor:
        """State of the last token of the system prompt and question, read without the image."""
        return self.text_decoder(input_ids=tokens[None]).last_hidden_state[0, -1]

    def generate(self, embeddings: torch.Tensor, positions: torch.Tensor,
                 max_new_tokens: int = 48) -> Tuple[List[List[int]], torch.Tensor]:
        """Greedy decoding that stops each row at [SEG] or at an end token.

        Returns:
            The answer tokens of every row, and the hidden state that follows [SEG], shape (B, dim).
        """
        embed = self.text_decoder.embed_tokens
        positions = positions[:, None].expand(-1, len(embeddings), -1)
        output = self.text_decoder(inputs_embeds=embeddings, position_ids=positions, use_cache=True)
        answers, running = [[] for _ in embeddings], [True] * len(embeddings)
        seg_state = torch.zeros_like(output.last_hidden_state[:, -1])
        for step in range(1, max_new_tokens + 1):
            token = F.linear(output.last_hidden_state[:, -1], embed.weight).argmax(-1)
            with_seg = []
            for row, value in enumerate(token.tolist()):
                if running[row]:
                    answers[row].append(value)
                    running[row] = value != self.seg_token and value not in self.end_tokens
                    if value == self.seg_token:
                        with_seg.append(row)
            if not (any(running) or with_seg):
                break
            output = self.text_decoder(inputs_embeds=embed(token)[:, None], position_ids=positions[..., -1:] + step,
                                       cache=output.cache, use_cache=True)
            seg_state[with_seg] = output.last_hidden_state[with_seg, -1]
        return answers, seg_state

    def forward(self, features: List[torch.Tensor], question: torch.Tensor, before: torch.Tensor,
                after: torch.Tensor) -> Tuple[List[List[int]], List[int], Optional[torch.Tensor]]:
        """Answer one request for a batch of windows.

        Args:
            features: Encoder feature maps of the windows.
            question: Output of `read_question` for this request.
            before: Tokens in front of the image (the system prompt).
            after: Tokens behind the image (the question and the start of the answer).

        Returns:
            The answer tokens of every window, the windows whose answer ends with [SEG], and
            the mask logits of those windows, shape (windows with [SEG], X, Y, Z).
        """
        batch = len(features[0])
        features = features[:-3] + self.question_gates(features[-3:], question)
        visual = self.visual_adapter(*features[-3:])
        embed = self.text_decoder.embed_tokens
        sequence = torch.cat((embed(before).expand(batch, -1, -1), visual.to(embed.weight.dtype),
                              embed(after).expand(batch, -1, -1)), 1)
        # Every token has three position ids. A text token uses the same number on all three. An image
        # token uses its grid coordinate, shifted by the length of the text in front of the image. The
        # text behind the image continues counting after the longest grid side.
        device = before.device
        grid = torch.stack(torch.meshgrid(*(torch.arange(n, device=device) for n in self.visual_grid),
                                          indexing="ij")).flatten(1)
        text = torch.arange(len(before) + len(after), device=device)
        text[len(before):] += max(self.visual_grid)
        positions = torch.cat((text[:len(before)].expand(3, -1), grid + len(before),
                               text[len(before):].expand(3, -1)), 1)
        answers, seg_state = self.generate(sequence, positions)
        rows = [row for row, answer in enumerate(answers) if answer[-1] == self.seg_token]
        if not rows:
            return answers, rows, None
        if len(rows) < batch:
            features = [feature[rows] for feature in features]
        query = self.seg_adapter(seg_state[rows])
        logits = self.decoder(features, [project(query) for project in self.query_projections])
        return answers, rows, logits
