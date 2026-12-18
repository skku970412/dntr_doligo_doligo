# DNTR · AI-TODv2 체크포인트 평가

[DNTR 원본 구현](https://github.com/hoiliu-0801/DNTR)에 AI-TODv2 데이터 로더와 평가 환경을 연결했습니다. 저장소에는 [10장 실행 점검](mmdet-dntr/report_rem.md)과 [50장 평가 결과](mmdet-dntr/report_50.md)가 있습니다.

## 1. 실험에서 고정한 조건

[체크포인트별 설정](mmdet-dntr/configs/aitod-dntr/aitod_CL_mask_from_ckpt.py)과 `epoch_36.pth`를 사용합니다. 10장 실행은 환경 점검을 위한 단계이고, 아래 결과는 **AI-TODv2의 50장 부분 집합**에 해당합니다.

## 2. 객체 크기별 차이

| 지표 | 전체 | 매우 작은 객체(vt) | 작은 객체(t) | 소형(s) | 중형(m) |
| --- | ---: | ---: | ---: | ---: | ---: |
| bbox mAP | 0.294 | 0.116 | 0.207 | 0.489 | 0.556 |

같은 표본에서 AP50은 0.659, AP75는 0.282였습니다. 특히 매우 작은 객체의 mAP가 전체보다 낮아, 전체 평균과 함께 크기별 결과를 살펴볼 필요가 있습니다. 50장에 등장하지 않은 클래스는 지표가 `NaN`일 수 있습니다.

[평가 보고서](mmdet-dntr/report_50.md)에는 oLRP 0.743과 위치 오차, 오탐, 미탐의 세부 값도 기록돼 있습니다. 다른 데이터 버전이나 체크포인트에서 얻은 결과와 비교할 때는 표본 구성을 먼저 맞춰야 합니다.

## 3. 평가 환경과 재현 명령

1. [환경 기록](mmdet-dntr/README_env.md)과 [테스트 의존성](mmdet-dntr/requirement_test.txt)에 맞춰 Python 3.10 가상환경을 구성합니다.
2. LRP와 크기별 평가를 사용하려면 [cocoapi-aitod](cocoapi-aitod/)의 `aitodpycocotools`를 같은 환경에 설치합니다.
3. AI-TODv2 이미지와 주석, `epoch_36.pth`를 별도로 준비합니다. [평가 코드](mmdet-dntr/tools/test.py)는 `--max-samples`로 이미지 수를 제한합니다.

```sh
cd mmdet-dntr
PYTHONNOUSERSITE=1 testvenv/bin/python tools/test.py configs/aitod-dntr/aitod_CL_mask_from_ckpt.py work_dirs/aitod_CL_mask/epoch_36.pth --max-samples 50 --eval bbox --work-dir work_dirs/eval_50
```

먼저 10장으로 동작을 확인하려면 `--max-samples 10`과 다른 출력 디렉터리를 지정합니다. [모델 구조 PDF](dnfpn_v2.pdf)와 [학습 진입점](mmdet-dntr/tools/train.py)도 확인할 수 있습니다.

## 4. 결과가 다를 때

| 증상 | 점검 항목 |
| --- | --- |
| PyTorch 버전이 다름 | 테스트용 Python 경로와 `PYTHONNOUSERSITE` 설정 |
| LRP 또는 크기별 항목이 없음 | 현재 환경에서 `aitodpycocotools`가 로딩되는지 확인 |
| 특정 클래스만 수치가 없음 | 표본의 주석에 해당 클래스가 존재하는지 확인 |

<details>
<summary>참고 문헌과 BibTeX</summary>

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

</details>

## 라이선스

본 저장소는 Apache License 2.0을 따릅니다. 자세한 내용은 [LICENSE](LICENSE)를 참고하세요.
