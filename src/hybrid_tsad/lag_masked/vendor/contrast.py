import torch
from torch import nn, Tensor
from .mixer import *
from .config import PatchDetectorConfig
from .utility import PositionalEncoding

def contrastive_loss(mask_embedding: Tensor,
                     origin_embedding: Tensor,
                     batch_size: int,
                     num_channels: int,
                     temperature: float = 0.1,
                     mask_pos: Tensor = None,
                     augmented_embedding: Tensor = None
                     ) -> Tensor:
    """
    Compute the contrastive
    @param temperature: contrastive temperature
    @param mask_embedding: [bs x n_vars x num_patch x d_model]
    @param origin_embedding: [bs x n_vars x num_patch x d_model]
    @param augmented_embedding: [bs x n_vars x num_patch x augment_num x d_model]
    @param mask_pos: [mask_num x 3]
    @return: loss
    """
    if mask_pos is not None:
        mask_embedding = mask_embedding[mask_pos[:, 0], mask_pos[:, 1], mask_pos[:, 2], :]
        origin_embedding = origin_embedding[mask_pos[:, 0], mask_pos[:, 1], mask_pos[:, 2], :]
        _, d_model = mask_embedding.shape
        # reshape to [bs x n_vars x num_patches x d_model]
        mask_embedding = mask_embedding.reshape(batch_size, num_channels, -1, d_model)
        origin_embedding = origin_embedding.reshape(batch_size, num_channels, -1, d_model)

    _, _, num_patches, _ = mask_embedding.shape

    loss_fun = nn.CrossEntropyLoss()
    # mask_origin_similarity [bs x n_vars x num_patches x num_patches]
    mask_origin_similarity = torch.matmul(mask_embedding, origin_embedding.transpose(-1, -2)) / temperature
    mask_origin_similarity = mask_origin_similarity.reshape(batch_size * num_channels, num_patches, num_patches)
    label = torch.eye(num_patches, device=mask_origin_similarity.device)
    label = label.unsqueeze(0).repeat(batch_size * num_channels, 1, 1)
    loss = loss_fun(mask_origin_similarity, label)

    if augmented_embedding is not None:
        # augmented_embedding: [mask_num x aug_num x d_model]
        augmented_embedding = augmented_embedding[mask_pos[:, 0], mask_pos[:, 1], mask_pos[:, 2], :, :]
        _, aug_num, _ = augmented_embedding.shape
        augmented_embedding = augmented_embedding.reshape(batch_size, num_channels, -1, aug_num, d_model)
        # only take Diagonal element [mask_num x 1]
        mask_origin_similarity = torch.diagonal(mask_origin_similarity, dim1=-2, dim2=-1).unsqueeze(-1)
        # mask_augmented_similarity [mask_num x 4]
        mask_augmented_similarity = torch.matmul(mask_embedding.unsqueeze(-2),
                                                 augmented_embedding.transpose(-1, -2)).squeeze(-2)
        # obtain similarity matrix [mask_num x (1 + 4)]
        mask_augmented_similarity = mask_augmented_similarity.reshape(batch_size * num_channels, num_patches, -1)
        all_similarity = torch.cat([mask_origin_similarity, mask_augmented_similarity], dim=-1) / temperature
        all_similarity = all_similarity.reshape(-1, aug_num + 1)
        label = torch.ones(size=(all_similarity.shape[0], aug_num + 1), device=all_similarity.device)
        label[:, 1:] = 0
        weight = torch.ones(aug_num + 1, device=all_similarity.device) / aug_num
        weight[0] = 1

        loss_fun = nn.CrossEntropyLoss(reduction="mean", weight=weight)
        loss = loss_fun(all_similarity, label)

    return loss


class PatchTSMixerContrastBlock(nn.Module):
    """The main computing framework of the `PatchTSMixer` model.

    Args:
        config (`PatchTSMixerConfig`, *required*):
            Configuration.
    """

    def __init__(self, config: PatchDetectorConfig):
        super().__init__()

        num_layers = config.num_layers

        self.mixers = nn.ModuleList([PatchTSMixerLayer(config=config) for _ in range(num_layers)])

    def forward(self, hidden_state, output_hidden_states: bool = False):
        """
        Args:
            hidden_state (`torch.Tensor`): The input tensor.
            output_hidden_states (`bool`, *optional*, defaults to False.):
                Whether to output the hidden states as well.

        Returns:
            `torch.Tensor`: The embedding. `list`: List of all hidden states if `output_hidden_states` is set to
            `True`.
        """
        all_hidden_states = []

        embedding = hidden_state  # [bs x n_vars x num_patch x d_model]

        for mod in self.mixers:
            embedding = mod(embedding)
            embedding = embedding / torch.sqrt(torch.sum(embedding ** 2, dim=-1, keepdim=True) + 1e-4)
            if output_hidden_states:
                all_hidden_states.append(embedding)

        if output_hidden_states:
            return embedding, all_hidden_states
        else:
            return embedding, None


class PatchEmbedding(nn.Module):
    def __init__(self, config: PatchDetectorConfig):
        super().__init__()
        self.proj = nn.Linear(config.patch_length, config.d_model)
        if config.use_position_encoder:
            self.positional_encoder = PositionalEncoding(config, config.num_patches)
        else:
            self.positional_encoder = None

    def forward(self, patches: torch.Tensor):
        patches = self.proj(patches)
        if self.positional_encoder is not None:
            patches = self.positional_encoder(patches)

        patches = patches / torch.sqrt(torch.sum(patches ** 2, dim=-1, keepdim=True) + 1e-4)
        return patches


class PatchMixerContrastEncoder(nn.Module):
    def __init__(self, config: PatchDetectorConfig):
        super().__init__()
        self.patch_embedding = PatchEmbedding(config)
        if config.use_position_encoder:
            self.positional_encoder = PositionalEncoding(config, config.num_patches)
        else:
            self.positional_encoder = None
        self.mlp_mixer_encoder = PatchTSMixerContrastBlock(config=config)

    def forward(self,
                patch_inputs: Tensor,
                output_hidden_states: Optional[bool] = True):
        """
        Parameters:
           patch_inputs (`torch.Tensor` of shape `(batch_size, num_channels, num_patches, patch_length)`)
                Masked patched input
            output_hidden_states (`bool`, *optional*):
                Whether or not to return the hidden states of all layers
        """

        patches = self.patch_embedding(patch_inputs)  # patches [bs x n_vars x num_patch x d_model]

        last_hidden_state, hidden_states = self.mlp_mixer_encoder(
            hidden_state=patches,
            output_hidden_states=output_hidden_states)

        return PatchTSMixerEncoderOutput(last_hidden_state=last_hidden_state,
                                         hidden_states=hidden_states)


