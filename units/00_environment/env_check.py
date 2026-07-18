"""Part 0 — 실습 환경 확인 & 재현성 테스트.

로드맵 산출물: torch.cuda.is_available()가 도는 환경 + 시드 유틸 하나.
점검: 같은 코드를 두 번 돌렸을 때 결과가 동일한가?
"""
import platform
import random
import sys

import numpy as np
import torch


def set_seed(seed: int = 0) -> None:
    """이후 모든 유닛에서 재사용할 시드 고정 유틸."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sample() -> torch.Tensor:
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.randn(3, device=device)


if __name__ == "__main__":
    print("=== 환경 ===")
    print("python:", sys.version.split()[0], "|", platform.platform())
    print("numpy :", np.__version__)
    print("torch :", torch.__version__)
    print("cuda available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("device:", torch.cuda.get_device_name(0))
        # 로드맵 메모 검증: T4(Turing)는 bf16 하드웨어 미지원 → False 예상
        print("bf16 supported:", torch.cuda.is_bf16_supported())

    print("\n=== 재현성 테스트 (같은 시드 -> 같은 결과) ===")
    a = _sample()
    b = _sample()
    print("run1:", a.tolist())
    print("run2:", b.tolist())
    print("identical:", torch.equal(a, b))
