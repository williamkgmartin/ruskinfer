"""The sigmoid router's renormalised weights stay a ratio of sigmoids however small those are."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.mark.parametrize("k", [1, 2, 4])
def test_weights_sum_to_one_for_very_negative_logits(k):
    from freetoken.kernel.triton.moe_router import fused_topk_sigmoid
    # from an ordinary row down to one whose sigmoids underflow fp32
    logits = -torch.arange(0, 400, 0.25, dtype=torch.float32, device="cuda")[:, None] - torch.arange(8, device="cuda") * 0.5
    w, ids = fused_topk_sigmoid(logits, torch.zeros(8, device="cuda"), k, True)
    exact = torch.softmax(torch.nn.functional.logsigmoid(logits.double()).gather(1, ids.long()), -1)
    assert ((w.double() - exact).abs() <= 8 * torch.finfo(torch.float32).eps).all()
