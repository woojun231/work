# -*- coding: utf-8 -*-
"""
ADMET Dashboard - Flask Backend
TDC 데이터로 학습된 14개 ML 모델을 사용하여
약물의 ADMET 특성을 예측하고 시각화합니다.
"""
import os
import sys
import json
import threading
import pickle
import numpy as np
import requests
import warnings

# 모든 경고 메시지 비활성화 (I/O 병목 제거)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from flask import Flask, render_template, request, jsonify

# RDKit, sklearn, TDC 임포트를 최상단으로 이동 (속도 최적화)
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
    from rdkit.Chem.Draw import rdMolDraw2D
    from rdkit import RDLogger
    # RDKit 자체 경고 로깅 비활성화
    RDLogger.DisableLog('rdApp.*')
except ImportError:
    print("[WARN] RDKit is not installed or import failed.")

try:
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
except ImportError:
    print("[WARN] scikit-learn is not installed or import failed.")

try:
    from tdc.single_pred import ADME, Tox
    dc_map = {'ADME': ADME, 'Tox': Tox}
except ImportError:
    print("[WARN] PyTDC is not installed or import failed.")

app = Flask(__name__)

# ─────────────────────────────────────────────────────────────
# Global State
# ─────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'admet_models.pkl')
_models = {}
_status = {
    'ready': False,
    'training': False,
    'progress': 0,
    'current': '',
    'error': None
}

# ─────────────────────────────────────────────────────────────
# RDKit Utilities
# ─────────────────────────────────────────────────────────────
def get_fingerprint(smiles, n_bits=1024):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        # 최신 RDKit의 MorganGenerator 사용 시도 (경고 발생 최소화)
        try:
            from rdkit.Chem import rdFingerprintGenerator
            gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)
            fp = gen.GetFingerprint(mol)
            return np.array(fp)
        except (ImportError, AttributeError):
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=n_bits)
            return np.array(fp)
    except Exception as e:
        print(f"[FP Error] {e}")
        return None


def get_mol_properties(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        mw  = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        hbd = rdMolDescriptors.CalcNumHBD(mol)
        hba = rdMolDescriptors.CalcNumHBA(mol)
        return {
            'MW':         round(mw, 2),
            'LogP':       round(logp, 2),
            'HBD':        int(hbd),
            'HBA':        int(hba),
            'TPSA':       round(float(rdMolDescriptors.CalcTPSA(mol)), 2),
            'RotBonds':   int(rdMolDescriptors.CalcNumRotatableBonds(mol)),
            'AromaticRings': int(rdMolDescriptors.CalcNumAromaticRings(mol)),
            'Lipinski':   bool(mw <= 500 and logp <= 5 and hbd <= 5 and hba <= 10),
        }
    except Exception as e:
        print(f"[Props Error] {e}")
        return None


def get_mol_svg(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        drawer = rdMolDraw2D.MolDraw2DSVG(360, 260)
        opts = drawer.drawOptions()
        opts.padding = 0.1
        opts.backgroundColour = (0.05, 0.07, 0.12, 1.0)
        opts.atomLabelFontSize = 0.65
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        return drawer.GetDrawingText()
    except Exception as e:
        print(f"[SVG Error] {e}")
        return None


# ─────────────────────────────────────────────────────────────
# PubChem API
# ─────────────────────────────────────────────────────────────
def name_to_smiles(drug_name):
    try:
        encoded = requests.utils.quote(drug_name)
        url = (f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
               f"{encoded}/property/IsomericSMILES,IUPACName,MolecularFormula/JSON")
        resp = requests.get(url, timeout=10)
        if resp.status_code == 200:
            props = resp.json()['PropertyTable']['Properties'][0]
            return {
                'smiles':   props.get('IsomericSMILES', ''),
                'iupac':    props.get('IUPACName', drug_name),
                'formula':  props.get('MolecularFormula', ''),
            }
    except Exception as e:
        print(f"[PubChem Error] {e}")
    return None


# ─────────────────────────────────────────────────────────────
# Model Training
# ─────────────────────────────────────────────────────────────
DATASET_CONFIGS = [
    # (dataset_name, task_type, tdc_class, max_samples)
    ('Caco2_Wang',              'regression',     'ADME', 3000),
    ('HIA_Hou',                 'classification', 'ADME', None),
    ('Pgp_Broccatelli',         'classification', 'ADME', None),
    ('Bioavailability_Ma',      'classification', 'ADME', None),
    ('BBB_Martins',             'classification', 'ADME', 2000),
    ('PPBR_AZ',                 'regression',     'ADME', None),
    ('VDss_Lombardo',           'regression',     'ADME', None),
    ('CYP1A2_Veith',            'classification', 'ADME', 3000),
    ('CYP2C9_Veith',            'classification', 'ADME', 3000),
    ('CYP3A4_Veith',            'classification', 'ADME', 3000),
    ('Half_Life_Obach',         'regression',     'ADME', None),
    ('hERG',                    'classification', 'Tox',  None),
    ('AMES',                    'classification', 'Tox',  3000),
    ('DILI',                    'classification', 'Tox',  None),
]


def _train_background():
    global _models, _status
    _status['training'] = True
    total = len(DATASET_CONFIGS)

    try:
        trained = {}
        for i, (name, task_type, dc_str, max_s) in enumerate(DATASET_CONFIGS):
            _status['progress'] = int(i / total * 100)
            _status['current']  = name
            print(f"  [{i+1}/{total}] Training {name}...")
            try:
                dc   = dc_map[dc_str]
                data = dc(name=name)
                df   = data.get_data()
                if max_s and len(df) > max_s:
                    df = df.sample(n=max_s, random_state=42)

                X, y = [], []
                for _, row in df.iterrows():
                    fp = get_fingerprint(row['Drug'])
                    if fp is not None:
                        X.append(fp)
                        y.append(row['Y'])

                if len(X) < 10:
                    print(f"    [SKIP] Not enough samples")
                    continue

                X, y = np.array(X), np.array(y)
                kwargs = dict(n_estimators=50, max_depth=12, random_state=42, n_jobs=-1)
                mdl = (RandomForestClassifier(**kwargs)
                       if task_type == 'classification'
                       else RandomForestRegressor(**kwargs))
                mdl.fit(X, y)
                trained[name] = {'model': mdl, 'type': task_type}
                print(f"    [OK] {name} trained on {len(X)} samples")

            except Exception as e:
                print(f"    [SKIP] {name}: {e}")

        with open(MODEL_PATH, 'wb') as f:
            pickle.dump(trained, f)

        _models.update(trained)
        _status.update({'ready': True, 'training': False,
                        'progress': 100, 'current': 'Done!'})
        print("[DONE] All models trained and cached!")

    except Exception as e:
        _status.update({'error': str(e), 'training': False})
        print(f"[ERROR] Training failed: {e}")


def init_models():
    """앱 시작 시 모델 로드 또는 학습"""
    if os.path.exists(MODEL_PATH):
        try:
            with open(MODEL_PATH, 'rb') as f:
                _models.update(pickle.load(f))
            _status.update({'ready': True, 'progress': 100})
            print(f"[OK] Loaded {len(_models)} models from cache.")
            return
        except Exception as e:
            print(f"[WARN] Cache load failed: {e} - Retraining...")

    print("[INFO] No model cache found. Training in background thread...")
    t = threading.Thread(target=_train_background, daemon=True)
    t.start()


# ─────────────────────────────────────────────────────────────
# Score Normalization
# ─────────────────────────────────────────────────────────────
def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def build_admet_scores(raw_preds):
    """원시 예측값 → 카테고리/세부 점수 (0~100)"""
    details = {}
    cat_vals = {'Absorption': [], 'Distribution': [],
                'Metabolism': [], 'Excretion': [], 'Toxicity': []}

    def add(cat, label, score, raw, unit, higher_better=True):
        score = round(clamp(score, 0, 100), 1)
        details[label] = {
            'score': score, 'raw': round(raw, 4),
            'unit': unit, 'higher_better': higher_better,
            'category': cat,
        }
        cat_vals[cat].append(score)

    # ── Absorption ─────────────────────────
    if 'Caco2_Wang' in raw_preds:
        v = raw_preds['Caco2_Wang']['raw']          # log Papp [-8, -4]
        s = (v + 8) / 4 * 100
        add('Absorption', 'Caco2 투과성', s, v, 'log Papp')

    if 'HIA_Hou' in raw_preds:
        p = raw_preds['HIA_Hou']['prob']
        add('Absorption', 'HIA (장 흡수율)', p * 100, p, 'Probability')

    if 'Pgp_Broccatelli' in raw_preds:
        p = raw_preds['Pgp_Broccatelli']['prob']
        add('Absorption', 'P-gp 억제 (낮을수록 好)',
            (1 - p) * 100, p, 'Inhibition Prob', False)

    if 'Bioavailability_Ma' in raw_preds:
        p = raw_preds['Bioavailability_Ma']['prob']
        add('Absorption', 'Oral 생체이용률', p * 100, p, 'Probability')

    # ── Distribution ───────────────────────
    if 'BBB_Martins' in raw_preds:
        p = raw_preds['BBB_Martins']['prob']
        add('Distribution', 'BBB 투과도', p * 100, p, 'Probability', None)

    if 'PPBR_AZ' in raw_preds:
        v = raw_preds['PPBR_AZ']['raw']             # % binding [0,100]
        add('Distribution', 'PPBR (혈장 단백 결합률)',
            (100 - clamp(v, 0, 100)), v, '%', False)

    if 'VDss_Lombardo' in raw_preds:
        v = raw_preds['VDss_Lombardo']['raw']        # log VDss
        s = clamp((v + 2) / 5 * 100, 0, 100)
        add('Distribution', 'VDss (분포 용적)', s, v, 'log L/kg')

    # ── Metabolism ─────────────────────────
    for cyp, label in [
        ('CYP1A2_Veith', 'CYP1A2 억제'),
        ('CYP2C9_Veith', 'CYP2C9 억제'),
        ('CYP3A4_Veith', 'CYP3A4 억제'),
    ]:
        if cyp in raw_preds:
            p = raw_preds[cyp]['prob']
            add('Metabolism', f'{label} (낮을수록 好)',
                (1 - p) * 100, p, 'Inhibition Prob', False)

    # ── Excretion ──────────────────────────
    if 'Half_Life_Obach' in raw_preds:
        v = raw_preds['Half_Life_Obach']['raw']      # hours
        s = clamp(v / 24 * 100, 0, 100)
        add('Excretion', '반감기 (Half-life)', s, v, 'hours')

    # ── Toxicity ───────────────────────────
    if 'hERG' in raw_preds:
        p = raw_preds['hERG']['prob']
        add('Toxicity', 'hERG (심장 독성)',
            (1 - p) * 100, p, 'Blockage Prob', False)

    if 'AMES' in raw_preds:
        p = raw_preds['AMES']['prob']
        add('Toxicity', 'AMES (변이원성)',
            (1 - p) * 100, p, 'Mutagenic Prob', False)

    if 'DILI' in raw_preds:
        p = raw_preds['DILI']['prob']
        add('Toxicity', 'DILI (간 독성)',
            (1 - p) * 100, p, 'Toxic Prob', False)

    # Category averages
    cat_scores = {
        cat: round(float(np.mean(vals)), 1) if vals else 0
        for cat, vals in cat_vals.items()
    }
    overall = round(float(np.mean([v for v in cat_scores.values() if v > 0])), 1)

    return cat_scores, details, overall


# ─────────────────────────────────────────────────────────────
# Flask Routes
# ─────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/status')
def api_status():
    return jsonify(_status)


@app.route('/api/predict', methods=['POST'])
def api_predict():
    if not _status['ready']:
        return jsonify({'error': '모델 학습 중입니다. 잠시 후 다시 시도해 주세요.'}), 503

    data = request.get_json(force=True)
    input_str = (data.get('input') or '').strip()
    if not input_str:
        return jsonify({'error': '입력값이 필요합니다.'}), 400

    # Determine SMILES
    smiles      = input_str
    drug_name   = input_str
    iupac_name  = None
    formula     = None

    if Chem.MolFromSmiles(input_str) is None:
        result = name_to_smiles(input_str)
        if result is None:
            return jsonify({
                'error': f'"{input_str}"을(를) PubChem에서 찾을 수 없습니다. '
                          'SMILES를 직접 입력해 보세요.'
            }), 400
        smiles     = result['smiles']
        iupac_name = result.get('iupac')
        formula    = result.get('formula')

    mol_props = get_mol_properties(smiles)
    if mol_props is None:
        return jsonify({'error': '유효하지 않은 SMILES입니다.'}), 400

    svg = get_mol_svg(smiles)
    fp  = get_fingerprint(smiles)
    if fp is None:
        return jsonify({'error': 'Fingerprint 계산에 실패했습니다.'}), 400

    fp2d = fp.reshape(1, -1)
    raw_preds = {}
    for name, mdata in _models.items():
        try:
            mdl  = mdata['model']
            task = mdata['type']
            if task == 'classification':
                prob = float(mdl.predict_proba(fp2d)[0][1])
                raw_preds[name] = {'prob': prob, 'type': 'classification'}
            else:
                val = float(mdl.predict(fp2d)[0])
                raw_preds[name] = {'raw': val, 'type': 'regression'}
        except Exception as e:
            print(f"[Pred Error] {name}: {e}")

    cat_scores, detail_scores, overall = build_admet_scores(raw_preds)

    return jsonify({
        'drug_name':    drug_name,
        'iupac_name':   iupac_name,
        'formula':      formula,
        'smiles':       smiles,
        'mol_props':    mol_props,
        'mol_svg':      svg,
        'admet_scores': cat_scores,
        'detail_scores': detail_scores,
        'overall':      overall,
    })


# ─────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("=" * 50)
    print("  ADMET Dashboard")
    print("  http://localhost:5000")
    print("=" * 50)
    init_models()
    app.run(debug=False, port=5000, use_reloader=False)
