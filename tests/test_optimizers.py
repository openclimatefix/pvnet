from torch import nn

from pvnet.optimizers import EmbAdamWReduceLROnPlateau


def test_emb_adamw_param_groups():
    # MultiheadAttention has its own parameters as well as a child module
    model = nn.ModuleDict(
        {
            "embedding": nn.Embedding(num_embeddings=4, embedding_dim=8),
            "attention": nn.MultiheadAttention(embed_dim=8, num_heads=2),
        }
    )

    decay_group, no_decay_group = EmbAdamWReduceLROnPlateau()(model)["optimizer"].param_groups

    decay_ids = {id(p) for p in decay_group["params"]}
    no_decay_ids = {id(p) for p in no_decay_group["params"]}

    # Every parameter is optimised, and only the embedding avoids weight decay
    assert no_decay_ids == {id(model["embedding"].weight)}
    assert decay_ids == {id(p) for p in model["attention"].parameters()}
    assert no_decay_group["weight_decay"] == 0.0
