# DNTR · AI-TODv2 체크포인트 평가

[DNTR 원본 구현](https://github.com/hoiliu-0801/DNTR)에 AI-TODv2 데이터 로더와 평가 환경을 연결했습니다. 저장소에는 [10장 실행 점검](mmdet-dntr/report_rem.md)과 [50장 평가 결과](mmdet-dntr/report_50.md)가 있습니다.

| 평가 범위 | bbox mAP | AP50 | AP75 |
| --- | ---: | ---: | ---: |
| AI-TODv2 50장 · epoch 36 | 0.294 | 0.659 | 0.282 |

이 수치는 [체크포인트 설정](mmdet-dntr/configs/aitod-dntr/aitod_CL_mask_from_ckpt.py)을 사용한 부분 평가입니다. 같은 모델 이름이라도 데이터셋 버전과 표본을 맞춰야 수치를 비교할 수 있습니다.

## 재현 순서

1. [환경 기록](mmdet-dntr/README_env.md)과 [테스트 의존성](mmdet-dntr/requirement_test.txt)에 맞춰 Python 3.10 가상환경을 구성합니다.
2. LRP와 크기별 평가를 사용하려면 [cocoapi-aitod](cocoapi-aitod/)의 `aitodpycocotools`를 같은 환경에 설치합니다.
3. AI-TODv2 이미지와 주석, `epoch_36.pth`를 별도로 준비합니다. [평가 코드](mmdet-dntr/tools/test.py)는 `--max-samples`로 이미지 수를 제한합니다.

```sh
cd mmdet-dntr
PYTHONNOUSERSITE=1 testvenv/bin/python tools/test.py configs/aitod-dntr/aitod_CL_mask_from_ckpt.py work_dirs/aitod_CL_mask/epoch_36.pth --max-samples 50 --eval bbox --work-dir work_dirs/eval_50
```

먼저 10장으로 동작을 확인하려면 `--max-samples 10`과 다른 출력 디렉터리를 지정합니다. [모델 구조 PDF](dnfpn_v2.pdf)와 [학습 진입점](mmdet-dntr/tools/train.py)도 확인할 수 있습니다.

## 참고 & 인용
DNTR 및 연관 연구를 인용할 때 아래 BibTeX을 사용하세요.

```bibtex
@article{liu2024dntr,
  author    = {Hou-I Liu and Yu-Wen Tseng and Kai-Cheng Chang and Pin-Jyun Wang and Hong-Han Shuai and Wen-Huang Cheng},
  title     = {A DeNoising FPN With Transformer R-CNN for Tiny Object Detection},
  journal   = {IEEE Transactions on Geoscience and Remote Sensing},
  year      = {2024}
}

@inproceedings{huang2024dq,
  author    = {Yi-Xin Huang and Hou-I Liu and Hong-Han Shuai and Wen-Huang Cheng},
  title     = {DQ-DETR: DETR with Dynamic Query for Tiny Object Detection},
  booktitle = {European Conference on Computer Vision},
  year      = {2025}
}
```

## 라이선스
본 저장소는 Apache License 2.0을 따릅니다. 자세한 내용은 [LICENSE](LICENSE)를 참고하세요.
