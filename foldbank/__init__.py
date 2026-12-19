"""FoldBank: Cross-family weight borrowing with exact linear folding."""

from foldbank.align import (
    align_hidden_states_procrustes,
    extract_and_align_donor,
    word_ending_token_indices,
)
from foldbank.bank import (
    FoldBankConfig,
    FoldBankLinear,
    OrthogonalMap,
    attach_foldbank,
    build_foldbank_param_groups,
    donor_weight_shares,
    set_eval_weight_cache,
)
from foldbank.fold import fold_model, verify_exact_fold
from foldbank.model_15m import (
    TinyTransformerConfig,
    TinyTransformerLM,
    build_15m_transformer,
    build_15m_v2_transformer,
)
from foldbank.project_bank import (
    extract_donor_block_weights,
    load_donor_bank_safetensors,
    make_random_orthogonal_control,
    make_shuffled_projection_control,
    project_donor_block_all7,
    project_donor_linear_weights,
    project_weight_matrix,
    save_donor_bank_safetensors,
    warm_start_model_from_banks,
)

__all__ = [
    "FoldBankConfig",
    "FoldBankLinear",
    "OrthogonalMap",
    "TinyTransformerConfig",
    "TinyTransformerLM",
    "align_hidden_states_procrustes",
    "attach_foldbank",
    "build_15m_transformer",
    "build_15m_v2_transformer",
    "build_foldbank_param_groups",
    "donor_weight_shares",
    "extract_and_align_donor",
    "extract_donor_block_weights",
    "fold_model",
    "load_donor_bank_safetensors",
    "make_random_orthogonal_control",
    "make_shuffled_projection_control",
    "project_donor_block_all7",
    "project_donor_linear_weights",
    "project_weight_matrix",
    "save_donor_bank_safetensors",
    "set_eval_weight_cache",
    "verify_exact_fold",
    "warm_start_model_from_banks",
    "word_ending_token_indices",
]
