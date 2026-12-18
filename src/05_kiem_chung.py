"""Bước 05: Kiểm tra hai bảng dự đoán và đối chứng giữa các kịch bản AIT-LDS."""
from pathlib import Path
from importlib import import_module
import json
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, auc, confusion_matrix
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

model = import_module("03_train_and_evaluate")
ROOT = Path(__file__).resolve().parents[1]
T = ROOT / 'outputs' / 'tables'
DATA = ROOT / 'data' / 'processed'


def check_predictions(domain):
    frame = pd.read_csv(T / f'{domain}_test_predictions.csv')
    scores = pd.read_csv(T / f'{domain}_results.csv')
    areas = {}
    for rec in scores.to_dict('records'):
        slug = rec['Model'].split()[0].lower().replace('-', '')
        y, s = frame.label.to_numpy(), frame['score_' + slug].to_numpy()
        mask = frame['pred_' + slug].to_numpy()
        assert np.array_equal(confusion_matrix(y, mask).ravel(),
                              [rec[k] for k in ['TN','FP','FN','TP']])
        prec, recall, _ = precision_recall_curve(y, s)
        areas[slug] = float(auc(recall, prec))
        m = model.compute_metrics(y, s, rec['Threshold'])
        # Các ngưỡng trong CSV đã được làm tròn tới 6 chữ số.
        for k in ['PR_AUC','AP','ROC_AUC']:
            assert np.isclose(m[k], rec[k])
        tp, tn, fp, fn = [rec[k] for k in ['TP','TN','FP','FN']]
        for k, val in zip(['Precision','Recall','F1_Score','FPR','Accuracy'],
                          [tp/(tp+fp),tp/(tp+fn),2*tp/(2*tp+fp+fn),fp/(tn+fp),(tn+tp)/len(y)]):
            assert round(val, 4) == rec[k]
    return areas


def normal_only_web(web):
    """Dùng toàn bộ 18 biến gốc, chỉ dùng nhãn 0 của fox để học PCA và đặt ngưỡng."""
    background = web[(web.scenario == 'fox') & (web.label == 0)]
    train = background[background.split == 'train']
    calibration = background[background.split == 'val']
    assert len(train) == 16263 and len(calibration) == 8888
    assert train.window_start.max() < calibration.window_start.min()
    cols = model.WEB_FEATURES + ['unique_url_count', 'err_4xx_ratio']
    logs = model.WEB_LOG_COLS + ['unique_url_count']
    x = model.preprocess_matrix(train, cols, logs)
    scaler = StandardScaler().fit(x)
    pca = PCA(n_components=0.80, svd_solver='full').fit(scaler.transform(x))

    def score(frame):
        scaled = scaler.transform(model.preprocess_matrix(frame, cols, logs))
        diff = scaled - pca.inverse_transform(pca.transform(scaled))
        return np.mean(diff ** 2, axis=1)

    # Cùng mức FPR mục tiêu 1,5% như cấu hình Web chính.
    cut = float(np.quantile(score(calibration), 0.985))
    test = web[web.split == 'test']
    assert set(test.scenario) == {'harrison'}
    assert calibration.window_start.max() < test.window_start.min()
    values = score(test)
    rec = model.compute_metrics(test.label.to_numpy(), values, cut)
    rec.update(Train=len(train), Validation=len(calibration),
               Components=int(pca.n_components_), Quantile=0.985,
               Detected=test[values >= cut].attack_type.value_counts().to_dict())
    return rec


def compare_web(web):
    fox = web.loc[(web.scenario == 'fox') & (web.split == 'train')]
    val = web.loc[web.split == 'val']
    test = web.loc[web.split == 'test']
    assert not fox.label.any() and set(val.scenario) == {'fox'}
    assert set(test.scenario) == {'harrison'}
    assert fox.window_start.max() < val.window_start.min()
    assert val.window_start.max() < test.window_start.min()
    results = {}
    for name, tr, cols, logs in [
        ('mixed16', web.loc[web.split=='train'], model.WEB_FEATURES, model.WEB_LOG_COLS),
        ('fox16', fox, model.WEB_FEATURES, model.WEB_LOG_COLS),
        ('fox18', fox, model.WEB_FEATURES+['unique_url_count','err_4xx_ratio'],
         model.WEB_LOG_COLS+['unique_url_count'])]:
        a, b, c = [model.preprocess_matrix(x, cols, logs) for x in (tr,val,test)]
        scaler = StandardScaler().fit(a)
        x = scaler.transform(a)
        pca = PCA(n_components=0.80, svd_solver='full').fit(x)
        def residuals(z):
            z = scaler.transform(z)
            return (z - pca.inverse_transform(pca.transform(z)))**2
        sv = residuals(b).mean(axis=1)
        errors = residuals(c)
        st = errors.mean(axis=1)
        cut = model.select_threshold_on_val(val.label.values, sv, max_fpr=0.015)
        pred = st >= cut
        rec = model.compute_metrics(test.label.to_numpy(), st, cut)
        rec['Train'] = len(tr)
        rec['Components'] = int(pca.n_components_)
        rec['Val'] = model.compute_metrics(val.label.to_numpy(), sv, cut)
        rec['Detected'] = test[pred].attack_type.value_counts().to_dict()
        if name == 'mixed16':
            saved = pd.read_csv(T/'web_test_predictions.csv')
            assert np.allclose(st, saved.score_pca)
            rec['error_shares'] = {}
            for label, mask in [('FP', (test.label==0)&pred), ('Dirb',test.attack_type=='dirb_scan'),
                                ('Webshell',test.attack_type=='webshell_rce')]:
                sums = errors[mask].sum(axis=0)
                rec['error_shares'][label] = dict(zip(cols, (100*sums/sums.sum()).round(2).tolist()))
        results[name] = rec
    # Đối chứng bằng số yêu cầu, xét mọi giá trị phân biệt trong tập xác thực fox.
    candidates = np.unique(val.req_count)
    best = None
    for k in candidates:
        pred = val.req_count >= k
        tp = int((pred & (val.label==1)).sum())
        fp = int((pred & (val.label==0)).sum())
        if fp/(val.label==0).sum() <= 0.015:
            f1 = 2*tp / (val.label.sum()+tp+fp)
            if best is None or f1 > best[0]:
                best = (f1, int(k))
    cut = best[1]
    results['count'] = model.compute_metrics(test.label.to_numpy(), test.req_count.to_numpy(), cut)
    results['count']['Val'] = model.compute_metrics(val.label.to_numpy(), val.req_count.to_numpy(), cut)
    results['count']['Detected'] = test[test.req_count>=cut].attack_type.value_counts().to_dict()
    return results


if __name__ == '__main__':
    report = {'PR_AUC_trapezoidal': {d:check_predictions(d) for d in ('web','ssh')}}
    report['web'] = compare_web(pd.read_csv(DATA/'web_windows.csv'))
    report['normal_only_web'] = normal_only_web(pd.read_csv(DATA/'web_windows.csv'))
    (T/'kiem_chung.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
