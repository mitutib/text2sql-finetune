import pytest

pytest.importorskip("transformers")

from text2sql.model import load, quantization_config  # noqa: E402


def test_quantization_config():
    assert quantization_config("none") is None
    assert quantization_config("8bit").load_in_8bit
    four = quantization_config("4bit")
    assert four.load_in_4bit and four.bnb_4bit_quant_type == "nf4"
    with pytest.raises(ValueError):
        quantization_config("2bit")


def test_an_adapter_is_merged_before_quantizing():
    with pytest.raises(ValueError, match="merge"):
        load("any-model", adapter="outputs/lora", quantize="4bit")
