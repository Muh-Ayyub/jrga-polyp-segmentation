import pytest
import torch

from jrga.pranet_io import build_pranet
from jrga.wrapper import PraNetStages

DEV = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def nets():
    torch.manual_seed(0)
    base = build_pranet(None, DEV)  # random weights: enough to test the plumbing
    return base, PraNetStages(base).eval()


@pytest.fixture
def x():
    torch.manual_seed(1)
    return torch.randn(2, 3, 352, 352, device=DEV)


def test_no_injection_matches_original_exactly(nets, x):
    base, wrap = nets
    with torch.no_grad():
        ref, out = base(x), wrap(x)["logits"]
    for a, b in zip(ref, out):
        assert torch.equal(a, b)


def test_native_sizes(nets, x):
    _, wrap = nets
    with torch.no_grad():
        native = wrap(x)["native"]
    assert [tuple(t.shape[-2:]) for t in native] == [(44, 44), (11, 11), (22, 22), (44, 44)]


def test_injecting_the_true_map_changes_nothing(nets, x):
    _, wrap = nets
    with torch.no_grad():
        clean = wrap(x)
        n = clean["native"]
        inj = {"ra4": {"mask": n[0], "residual": n[0]},
               "ra3": {"mask": n[1], "residual": n[1]},
               "ra2": {"mask": n[2], "residual": n[2]}}
        out = wrap(x, inject=inj)
    for a, b in zip(clean["logits"], out["logits"]):
        assert torch.equal(a, b)


@pytest.mark.parametrize("path", ["mask", "residual"])
def test_ra4_injection_changes_ra4_and_later_stages_only(nets, x, path):
    _, wrap = nets
    with torch.no_grad():
        clean = wrap(x)
        out = wrap(x, inject={"ra4": {path: clean["native"][0] + 5.0}})
    c, o = clean["logits"], out["logits"]
    assert torch.equal(c[0], o[0])  # the PPD map is upstream: untouched
    for i in (1, 2, 3):
        assert not torch.equal(c[i], o[i])


def test_ra3_injection_leaves_earlier_stages_untouched(nets, x):
    _, wrap = nets
    with torch.no_grad():
        clean = wrap(x)
        bad = clean["native"][1] + 5.0
        out = wrap(x, inject={"ra3": {"mask": bad, "residual": bad}})
    c, o = clean["logits"], out["logits"]
    assert torch.equal(c[0], o[0]) and torch.equal(c[1], o[1])
    assert not torch.equal(c[2], o[2]) and not torch.equal(c[3], o[3])


def test_typos_in_inject_are_rejected(nets, x):
    _, wrap = nets
    with pytest.raises(AssertionError):
        wrap(x, inject={"ra5": {"mask": x}})
    with pytest.raises(AssertionError):
        wrap(x, inject={"ra4": {"mask_only": x}})