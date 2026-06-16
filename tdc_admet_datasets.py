# -*- coding: utf-8 -*-
"""
=============================================================
  Therapeutics Data Commons (TDC) - ADMET Dataset Loader
=============================================================
필수 패키지 설치:
    pip install PyTDC --no-deps
    pip install pandas numpy scikit-learn requests tqdm fuzzywuzzy openpyxl rdkit seaborn huggingface_hub

TDC 공식 문서: https://tdcommons.ai/
=============================================================
"""
import sys
# Windows cp949 환경에서 UTF-8 출력 강제
if sys.stdout.encoding != 'utf-8':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd

# ─────────────────────────────────────────────
# 0. 설치 확인
# ─────────────────────────────────────────────
try:
    from tdc.single_pred import ADME, Tox
    from tdc.benchmark_group import admet_group
    from tdc import utils
    print("[OK] PyTDC 패키지 로드 성공\n")
except ImportError:
    raise ImportError(
        "PyTDC 패키지가 설치되지 않았습니다.\n"
        "아래 명령어로 설치하세요:\n"
        "  pip install PyTDC --no-deps"
    )


# =====================================================================
# 1. 개별 ADME 데이터셋 로드 (tdc.single_pred.ADME)
# =====================================================================
print("=" * 60)
print("  [1] 개별 ADME 데이터셋 로드 예시")
print("=" * 60)

# ── 흡수 (Absorption) ────────────────────────────────────────
print("\n[흡수 - Absorption]")

# Caco-2 투과성 (장 투과성)
caco2 = ADME(name='Caco2_Wang')
df_caco2 = caco2.get_data()
print(f"  Caco2_Wang         : {df_caco2.shape[0]:>5}개 샘플  | 컬럼: {list(df_caco2.columns)}")

# HIA (Human Intestinal Absorption)
hia = ADME(name='HIA_Hou')
df_hia = hia.get_data()
print(f"  HIA_Hou            : {df_hia.shape[0]:>5}개 샘플  | 컬럼: {list(df_hia.columns)}")

# Pgp Inhibition
pgp = ADME(name='Pgp_Broccatelli')
df_pgp = pgp.get_data()
print(f"  Pgp_Broccatelli    : {df_pgp.shape[0]:>5}개 샘플  | 컬럼: {list(df_pgp.columns)}")

# Bioavailability
bioav = ADME(name='Bioavailability_Ma')
df_bioav = bioav.get_data()
print(f"  Bioavailability_Ma : {df_bioav.shape[0]:>5}개 샘플  | 컬럼: {list(df_bioav.columns)}")

# Lipophilicity
lipo = ADME(name='Lipophilicity_AstraZeneca')
df_lipo = lipo.get_data()
print(f"  Lipophilicity_AZ   : {df_lipo.shape[0]:>5}개 샘플  | 컬럼: {list(df_lipo.columns)}")

# Aqueous Solubility
sol = ADME(name='Solubility_AqSolDB')
df_sol = sol.get_data()
print(f"  Solubility_AqSolDB : {df_sol.shape[0]:>5}개 샘플  | 컬럼: {list(df_sol.columns)}")


# ── 분포 (Distribution) ──────────────────────────────────────
print("\n[분포 - Distribution]")

# BBB 투과성 (Blood-Brain Barrier)
bbb = ADME(name='BBB_Martins')
df_bbb = bbb.get_data()
print(f"  BBB_Martins        : {df_bbb.shape[0]:>5}개 샘플  | 컬럼: {list(df_bbb.columns)}")

# PPBR (혈장 단백 결합률)
ppbr = ADME(name='PPBR_AZ')
df_ppbr = ppbr.get_data()
print(f"  PPBR_AZ            : {df_ppbr.shape[0]:>5}개 샘플  | 컬럼: {list(df_ppbr.columns)}")

# VDss (분포 용적)
vdss = ADME(name='VDss_Lombardo')
df_vdss = vdss.get_data()
print(f"  VDss_Lombardo      : {df_vdss.shape[0]:>5}개 샘플  | 컬럼: {list(df_vdss.columns)}")


# ── 대사 (Metabolism) ────────────────────────────────────────
print("\n[대사 - Metabolism]")

cyp1a2 = ADME(name='CYP1A2_Veith')
df_cyp1a2 = cyp1a2.get_data()
print(f"  CYP1A2_Veith       : {df_cyp1a2.shape[0]:>5}개 샘플  | 컬럼: {list(df_cyp1a2.columns)}")

cyp2c9 = ADME(name='CYP2C9_Veith')
df_cyp2c9 = cyp2c9.get_data()
print(f"  CYP2C9_Veith       : {df_cyp2c9.shape[0]:>5}개 샘플  | 컬럼: {list(df_cyp2c9.columns)}")

cyp3a4 = ADME(name='CYP3A4_Veith')
df_cyp3a4 = cyp3a4.get_data()
print(f"  CYP3A4_Veith       : {df_cyp3a4.shape[0]:>5}개 샘플  | 컬럼: {list(df_cyp3a4.columns)}")

cyp2c9_sub = ADME(name='CYP2C9_Substrate_CarbonMangels')
df_cyp2c9_sub = cyp2c9_sub.get_data()
print(f"  CYP2C9_Substrate   : {df_cyp2c9_sub.shape[0]:>5}개 샘플  | 컬럼: {list(df_cyp2c9_sub.columns)}")

cyp2d6_sub = ADME(name='CYP2D6_Substrate_CarbonMangels')
df_cyp2d6_sub = cyp2d6_sub.get_data()
print(f"  CYP2D6_Substrate   : {df_cyp2d6_sub.shape[0]:>5}개 샘플  | 컬럼: {list(df_cyp2d6_sub.columns)}")

cyp3a4_sub = ADME(name='CYP3A4_Substrate_CarbonMangels')
df_cyp3a4_sub = cyp3a4_sub.get_data()
print(f"  CYP3A4_Substrate   : {df_cyp3a4_sub.shape[0]:>5}개 샘플  | 컬럼: {list(df_cyp3a4_sub.columns)}")


# ── 배설 (Excretion) ─────────────────────────────────────────
print("\n[배설 - Excretion]")

halflife = ADME(name='Half_Life_Obach')
df_halflife = halflife.get_data()
print(f"  Half_Life_Obach    : {df_halflife.shape[0]:>5}개 샘플  | 컬럼: {list(df_halflife.columns)}")

cl_micro = ADME(name='Clearance_Microsome_AZ')
df_cl_micro = cl_micro.get_data()
print(f"  Clearance_Micro_AZ : {df_cl_micro.shape[0]:>5}개 샘플  | 컬럼: {list(df_cl_micro.columns)}")

cl_hep = ADME(name='Clearance_Hepatocyte_AZ')
df_cl_hep = cl_hep.get_data()
print(f"  Clearance_Hep_AZ   : {df_cl_hep.shape[0]:>5}개 샘플  | 컬럼: {list(df_cl_hep.columns)}")


# =====================================================================
# 2. 독성 (Toxicity) 데이터셋 로드
# =====================================================================
print("\n" + "=" * 60)
print("  [2] 독성 (Toxicity) 데이터셋 로드 예시")
print("=" * 60)

herg = Tox(name='hERG')
df_herg = herg.get_data()
print(f"\n  hERG               : {df_herg.shape[0]:>5}개 샘플  | 컬럼: {list(df_herg.columns)}")

ames = Tox(name='AMES')
df_ames = ames.get_data()
print(f"  AMES               : {df_ames.shape[0]:>5}개 샘플  | 컬럼: {list(df_ames.columns)}")

dili = Tox(name='DILI')
df_dili = dili.get_data()
print(f"  DILI               : {df_dili.shape[0]:>5}개 샘플  | 컬럼: {list(df_dili.columns)}")

clintox = Tox(name='ClinTox')
df_clintox = clintox.get_data()
print(f"  ClinTox            : {df_clintox.shape[0]:>5}개 샘플  | 컬럼: {list(df_clintox.columns)}")

ld50 = Tox(name='LD50_Zhu')
df_ld50 = ld50.get_data()
print(f"  LD50_Zhu           : {df_ld50.shape[0]:>5}개 샘플  | 컬럼: {list(df_ld50.columns)}")

skin = Tox(name='Skin_Reaction')
df_skin = skin.get_data()
print(f"  Skin_Reaction      : {df_skin.shape[0]:>5}개 샘플  | 컬럼: {list(df_skin.columns)}")


# =====================================================================
# 3. Train / Valid / Test 분할 (Scaffold Split)
# =====================================================================
print("\n" + "=" * 60)
print("  [3] 데이터 분할 예시 (Caco2_Wang - Scaffold Split)")
print("=" * 60)

split = caco2.get_split(method='scaffold', seed=42, frac=[0.7, 0.1, 0.2])
train_df = split['train']
valid_df = split['valid']
test_df  = split['test']

print(f"\n  Scaffold Split 결과:")
print(f"    Train  : {len(train_df):>5}개")
print(f"    Valid  : {len(valid_df):>5}개")
print(f"    Test   : {len(test_df):>5}개")
print(f"\n  Train 샘플 미리보기 (상위 3개):")
print(train_df.head(3).to_string(index=False))


# =====================================================================
# 4. ADMET Benchmark Group (표준 평가 프로토콜)
# =====================================================================
print("\n" + "=" * 60)
print("  [4] ADMET Benchmark Group (표준 평가)")
print("=" * 60)

try:
    admet_names = utils.retrieve_benchmark_names('ADMET_Group')
    print(f"\n  ADMET Benchmark Group 데이터셋 목록 ({len(admet_names)}개):")
    for i, name in enumerate(admet_names, 1):
        print(f"    {i:>2}. {name}")
except Exception as e:
    print(f"  (벤치마크 이름 조회 실패: {e})")

print("\n  admet_group으로 Caco2_Wang 로드 예시:")
group = admet_group(path='tdc_data/')
benchmark = group.get('Caco2_Wang')

train_val = benchmark['train_val']
test      = benchmark['test']
bm_name   = benchmark['name']

print(f"    이름      : {bm_name}")
print(f"    Train+Val : {len(train_val)}개")
print(f"    Test      : {len(test)}개")
print(f"    컬럼      : {list(train_val.columns)}")


# =====================================================================
# 5. 전체 데이터셋 요약표
# =====================================================================
print("\n" + "=" * 60)
print("  [5] 로드된 데이터셋 요약")
print("=" * 60)

summary = [
    ("Absorption", "Caco2_Wang",               "Regression",     len(df_caco2),      "MAE"),
    ("Absorption", "HIA_Hou",                   "Classification", len(df_hia),        "AUROC"),
    ("Absorption", "Pgp_Broccatelli",           "Classification", len(df_pgp),        "AUROC"),
    ("Absorption", "Bioavailability_Ma",        "Classification", len(df_bioav),      "AUROC"),
    ("Absorption", "Lipophilicity_AZ",          "Regression",     len(df_lipo),       "MAE"),
    ("Absorption", "Solubility_AqSolDB",        "Regression",     len(df_sol),        "MAE"),
    ("Distribution","BBB_Martins",              "Classification", len(df_bbb),        "AUROC"),
    ("Distribution","PPBR_AZ",                  "Regression",     len(df_ppbr),       "MAE"),
    ("Distribution","VDss_Lombardo",            "Regression",     len(df_vdss),       "Spearman"),
    ("Metabolism",  "CYP1A2_Veith",             "Classification", len(df_cyp1a2),     "AUROC"),
    ("Metabolism",  "CYP2C9_Veith",             "Classification", len(df_cyp2c9),     "AUROC"),
    ("Metabolism",  "CYP3A4_Veith",             "Classification", len(df_cyp3a4),     "AUROC"),
    ("Metabolism",  "CYP2C9_Substrate",         "Classification", len(df_cyp2c9_sub), "AUPRC"),
    ("Metabolism",  "CYP2D6_Substrate",         "Classification", len(df_cyp2d6_sub), "AUPRC"),
    ("Metabolism",  "CYP3A4_Substrate",         "Classification", len(df_cyp3a4_sub), "AUPRC"),
    ("Excretion",   "Half_Life_Obach",          "Regression",     len(df_halflife),   "Spearman"),
    ("Excretion",   "Clearance_Microsome_AZ",   "Regression",     len(df_cl_micro),   "Spearman"),
    ("Excretion",   "Clearance_Hepatocyte_AZ",  "Regression",     len(df_cl_hep),     "Spearman"),
    ("Toxicity",    "hERG",                     "Classification", len(df_herg),       "AUROC"),
    ("Toxicity",    "AMES",                     "Classification", len(df_ames),       "AUROC"),
    ("Toxicity",    "DILI",                     "Classification", len(df_dili),       "AUROC"),
    ("Toxicity",    "ClinTox",                  "Classification", len(df_clintox),    "AUROC"),
    ("Toxicity",    "LD50_Zhu",                 "Regression",     len(df_ld50),       "MAE"),
    ("Toxicity",    "Skin_Reaction",            "Classification", len(df_skin),       "AUROC"),
]

summary_df = pd.DataFrame(summary, columns=["Category", "Dataset", "Task", "Samples", "Metric"])
print()
print(summary_df.to_string(index=False))
print("\n[완료] 모든 데이터셋 로드 성공!")
