import pvnet.model_cards
from pvnet.models import BaseModel

card_path = f"{pvnet.model_cards.__path__[0]}/empty_model_card_template.md"


def test_save_pretrained(
    tmp_path,
    temporal_attention_model,
    raw_temporal_attention_model_kwargs,
    data_config_path,
    locations_csv_path,
):

    # Construct the model config
    model_config = {
        "_target_": "pvnet.models.TemporalAttentionModel",
        **raw_temporal_attention_model_kwargs,
    }

    # Save the model
    model_output_dir = f"{tmp_path}/saved_model"
    temporal_attention_model.save_pretrained(
        save_directory=model_output_dir,
        model_config=model_config,
        data_config_path=data_config_path,
        locations_path=locations_csv_path,
        wandb_repo="test",
        wandb_ids="abc",
        card_template_path=card_path,
        push_to_hub=False,
    )

    # Load the model
    _ = BaseModel.from_pretrained(model_id=model_output_dir, revision=None)
