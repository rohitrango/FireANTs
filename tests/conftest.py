import os
import pytest
import numpy as np
import SimpleITK as sitk
import torch
from pathlib import Path

@pytest.fixture
def test_data_dir():
    """Return the directory with test data."""
    return Path(__file__) / "test_data"

def dice_loss(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1e-5, reduce: bool = True) -> torch.Tensor:
    """Compute Dice loss between prediction and target tensors.
    
    Args:
        pred (torch.Tensor): Predicted tensor of shape (B, C, ...)
        target (torch.Tensor): Target tensor of shape (B, C, ...)
        smooth (float, optional): Smoothing factor to avoid division by zero. Default: 1e-5
        
    Returns:
        torch.Tensor: Average Dice loss value across batches and channels
    """
    # Flatten all dimensions after channel
    pred = pred.reshape(pred.size(0), pred.size(1), -1)  # (B, C, N)
    target = target.reshape(target.size(0), target.size(1), -1)  # (B, C, N)
    
    # Compute intersection and union
    intersection = torch.sum(pred * target, dim=2)  # (B, C)
    union = torch.sum(pred, dim=2) + torch.sum(target, dim=2)  # (B, C)
    
    # Compute Dice score
    dice = (2. * intersection + smooth) / (union + smooth)  # (B, C)
    
    # Return 1 - mean Dice (as a loss)
    # return 1 - dice.mean()
    return (1 - dice).mean() if reduce else (1 - dice)

# def pytest_addoption(parser):
#     parser.addoption(
#         "--skip-distributed",
#         action="store_true",
#         default=True,
#         help="skip distributed tests that require torchrun"
#     )

# def pytest_collection_modifyitems(config, items):
#     if config.getoption("--skip-distributed"):
#         skip_distributed = pytest.mark.skip(reason="need --no-skip-distributed option to run")
#         for item in items:
#             if "distributed" in item.keywords:
#                 item.add_marker(skip_distributed)

# ---------------------------------------------------------------------------
# OASIS test data (neurite-OASIS, Hugging Face: DalcaLab/neurite-oasis)
#
# The images are NOT stored in this repository: OASIS data may only be used under the
# OASIS Data Use Agreement (https://sites.wustl.edu/oasisbrains/home/access). Running the tests
# that need them downloads the few required files once into a local cache.
#   FIREANTS_TEST_OASIS_DIR  use an already-extracted neurite-OASIS tree (no download)
#   XDG_CACHE_HOME           cache root (default ~/.cache); files go to fireants-tests/neurite-oasis
# ---------------------------------------------------------------------------
OASIS_TAR_URL = "https://huggingface.co/datasets/DalcaLab/neurite-oasis/resolve/main/neurite-oasis.v1.0.tar"

# test file name -> (neurite-OASIS subject, file inside the subject directory)
# deformable pair = Learn2Reg OASIS validation images 1 and 2 (Learn2Reg OASIS_0395 / OASIS_0396 are
# the 395th / 396th subjects of neurite-OASIS); the images are swapped so that the initial Dice is < 0.6
OASIS_TEST_FILES = {
    "deformable_image_1.nii.gz": ("OASIS_OAS1_0439_MR1", "aligned_norm.nii.gz"),
    "deformable_seg_1.nii.gz": ("OASIS_OAS1_0439_MR1", "aligned_seg35.nii.gz"),
    "deformable_image_2.nii.gz": ("OASIS_OAS1_0438_MR1", "aligned_norm.nii.gz"),
    "deformable_seg_2.nii.gz": ("OASIS_OAS1_0438_MR1", "aligned_seg35.nii.gz"),
    # single-subject files used by the moments / rigid / affine tests (moving images are derived below)
    "oasis_157_image.nii.gz": ("OASIS_OAS1_0168_MR1", "aligned_norm.nii.gz"),
    "oasis_157_seg.nii.gz": ("OASIS_OAS1_0168_MR1", "aligned_seg35.nii.gz"),
}
# derived moving images: "<suffix>" -> file holding the linear part of the transform (ITK text format)
OASIS_DERIVED_VARIANTS = {"rotated": "rotated_transform.txt", "affine": "affine_transform.txt"}
# test modules that read the files above
OASIS_TEST_MODULES = {
    "test_deformable_registration", "test_optimizer_comparison",
    "test_precision_and_multiscale", "test_fusedops_gridsample_genericlabel",
    "test_basic_registration", "test_legacy_vs_quart_rigid",
}


def _fetch_oasis_files(root: Path, wanted: set):
    """Stream the neurite-OASIS tar and extract only the wanted '<subject>/<file>' members into root."""
    import shutil, tarfile, urllib.request
    with urllib.request.urlopen(OASIS_TAR_URL, timeout=60) as resp, tarfile.open(fileobj=resp, mode="r|") as tar:
        for member in tar:
            if member.name in wanted:
                dst = root / member.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                with open(str(dst) + ".part", "wb") as out:
                    shutil.copyfileobj(tar.extractfile(member), out)
                os.replace(str(dst) + ".part", dst)
                wanted.discard(member.name)
                if not wanted:
                    return
    raise RuntimeError(f"not found in the neurite-OASIS tar: {sorted(wanted)}")


def _make_oasis_variants(data_dir: Path):
    """Create oasis_157_{image,seg}_{rotated,affine}: the base subject resampled with the inverse of the matrix
    in tests/test_data/<variant>_transform.txt, applied about the image centre."""
    img, seg = sitk.ReadImage(str(data_dir / "oasis_157_image.nii.gz")), sitk.ReadImage(str(data_dir / "oasis_157_seg.nii.gz"))
    center = img.TransformContinuousIndexToPhysicalPoint([(n - 1) / 2 for n in img.GetSize()])
    for name, txt in OASIS_DERIVED_VARIANTS.items():
        params = next(l for l in open(data_dir / txt) if l.startswith("Parameters:")).split()[1:]
        tx = sitk.AffineTransform(3)
        tx.SetMatrix([float(x) for x in params[:9]])
        tx.SetCenter(center)
        tx = tx.GetInverse()
        moved = sitk.Resample(img, img, tx, sitk.sitkLinear, 0.0)
        # the tests rescale the moving image to the fixed image max; make that a no-op so that ANTs sees the same values
        moved = moved * (sitk.GetArrayViewFromImage(img).max() / sitk.GetArrayViewFromImage(moved).max())
        sitk.WriteImage(moved, str(data_dir / f"oasis_157_image_{name}.nii.gz"))
        sitk.WriteImage(sitk.Resample(seg, seg, tx, sitk.sitkNearestNeighbor, 0, seg.GetPixelID()), str(data_dir / f"oasis_157_seg_{name}.nii.gz"))


@pytest.fixture(scope="session")
def oasis_test_data():
    """Make sure tests/test_data holds the OASIS files listed in OASIS_TEST_FILES (download if missing)."""
    import shutil
    data_dir = Path(__file__).parent / "test_data"
    todo = {name: sf for name, sf in OASIS_TEST_FILES.items() if not (data_dir / name).exists()}
    derived = [f"oasis_157_{k}_{v}.nii.gz" for k in ("image", "seg") for v in OASIS_DERIVED_VARIANTS]
    if not todo and all((data_dir / f).exists() for f in derived):
        return
    env_dir = os.environ.get("FIREANTS_TEST_OASIS_DIR")
    root = Path(env_dir) if env_dir else Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "fireants-tests" / "neurite-oasis"
    missing = {f"{s}/{f}" for s, f in todo.values() if not (root / s / f).exists()}
    if missing and env_dir:
        pytest.skip(f"FIREANTS_TEST_OASIS_DIR={env_dir} is missing {sorted(missing)}")
    if missing:
        try:
            _fetch_oasis_files(root, missing)
        except Exception as e:  # offline, server error, ...
            pytest.skip(f"could not download OASIS test data from Hugging Face: {e}")
    for name, (s, f) in todo.items():
        shutil.copy(root / s / f, data_dir / name)
    _make_oasis_variants(data_dir)


@pytest.fixture(autouse=True, scope="module")
def _oasis_for_module(request):
    if request.module.__name__.split(".")[-1] in OASIS_TEST_MODULES:
        request.getfixturevalue("oasis_test_data")
