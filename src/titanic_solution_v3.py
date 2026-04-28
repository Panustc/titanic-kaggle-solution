"""
Kaggle Titanic v3 - 参考 0.8134 GitHub 方案升级
=================================================
核心改动（vs v2）：
  1. Title 6 分组（Mr/Miss/Mrs/Master/Officer/Royalty）
  2. RandomForest GridSearchCV 精细调参
  3. 5 折 CV（小数据集更稳）
  4. 多模型投票 + 加权集成 + 阈值搜索
  5. 生成 3 种 submission 供对比提交
"""

import os, re, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegressionCV
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                               GradientBoostingClassifier, VotingClassifier)
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

warnings.filterwarnings('ignore')
np.random.seed(42)

BASE_DIR = r'C:\Users\zy-user\Desktop\kaggle竞赛\titanic'
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 1. 特征工程（对齐 0.8134 方案 + 增强）
# ============================================================

TITLE_MAP = {
    'Mr': 'Mr', 'Miss': 'Miss', 'Mrs': 'Mrs', 'Master': 'Master',
    'Mlle': 'Miss', 'Ms': 'Miss', 'Mme': 'Mrs',
    'Dr': 'Officer', 'Rev': 'Officer', 'Col': 'Officer',
    'Major': 'Officer', 'Capt': 'Officer',
    'Sir': 'Royalty', 'Don': 'Royalty', 'Lady': 'Royalty',
    'Countess': 'Royalty', 'Jonkheer': 'Royalty', 'Dona': 'Royalty',
}


def build_features(train_raw, test_raw):
    """构建特征，返回 (train_df, test_df, feature_cols)"""
    combined = pd.concat([train_raw, test_raw], sort=False).reset_index(drop=True)
    n_train = len(train_raw)

    # --- Title（6 类）---
    combined['Title'] = combined['Name'].apply(
        lambda n: re.search(r' ([A-Za-z]+)\.', n).group(1) if re.search(r' ([A-Za-z]+)\.', n) else 'Rare'
    )
    combined['Title'] = combined['Title'].map(TITLE_MAP).fillna('Rare')

    # --- Age：按 Sex + Pclass + Title 分组中位数填充（只用训练集统计量）---
    age_medians = combined.iloc[:n_train].groupby(['Sex', 'Pclass', 'Title'])['Age'].median()

    def fill_age(row):
        if pd.notna(row['Age']):
            return row['Age']
        key = (row['Sex'], row['Pclass'], row['Title'])
        if key in age_medians.index:
            return age_medians[key]
        return combined.iloc[:n_train]['Age'].median()

    combined['Age'] = combined.apply(fill_age, axis=1)

    # --- Fare ---
    train_fare_mean = combined.iloc[:n_train]['Fare'].mean()
    combined['Fare'] = combined['Fare'].fillna(train_fare_mean)

    # --- Embarked ---
    combined['Embarked'] = combined['Embarked'].fillna('S')

    # --- Family ---
    combined['FamilySize'] = combined['SibSp'] + combined['Parch'] + 1
    combined['Singleton'] = (combined['FamilySize'] == 1).astype(int)
    combined['SmallFamily'] = ((combined['FamilySize'] >= 2) & (combined['FamilySize'] <= 4)).astype(int)
    combined['LargeFamily'] = (combined['FamilySize'] >= 5).astype(int)

    # --- Cabin ---
    combined['CabinKnown'] = combined['Cabin'].notnull().astype(int)
    combined['CabinDeck'] = combined['Cabin'].astype(str).str[0].replace('n', 'U')

    # --- Ticket Prefix ---
    def ticket_prefix(t):
        t = str(t).replace('.', '').replace('/', '').strip().upper()
        parts = t.split()
        return ''.join(p for p in parts[:-1]) if len(parts) > 1 else 'NONE'

    combined['TicketPrefix'] = combined['Ticket'].apply(ticket_prefix)
    combined['TicketGroupSize'] = combined.groupby('Ticket')['Ticket'].transform('count')

    # --- 衍生数值 ---
    combined['FareLog'] = np.log1p(combined['Fare'])
    combined['FarePerPerson'] = combined['Fare'] / combined['FamilySize']
    combined['AgeClass'] = combined['Age'] * combined['Pclass']
    combined['IsChild'] = (combined['Age'] <= 12).astype(int)
    combined['IsOld'] = (combined['Age'] >= 60).astype(int)

    # --- Sex 编码 ---
    combined['Sex'] = combined['Sex'].map({'male': 0, 'female': 1})

    # --- Dummy 编码 ---
    dummy_cols = ['Title', 'Embarked', 'CabinDeck', 'TicketPrefix', 'Pclass']
    combined['Pclass'] = combined['Pclass'].astype(str)
    combined = pd.get_dummies(combined, columns=dummy_cols, drop_first=False)

    # --- 丢掉无用列 ---
    drop_cols = ['PassengerId', 'Name', 'Ticket', 'Cabin', 'Survived']
    for c in drop_cols:
        if c in combined.columns:
            combined = combined.drop(columns=[c])

    # --- 拆分 ---
    X_train = combined.iloc[:n_train].reset_index(drop=True)
    X_test = combined.iloc[n_train:].reset_index(drop=True)
    feature_cols = list(X_train.columns)

    return X_train, X_test, feature_cols


# ============================================================
# 2. GridSearch 调参 RandomForest（核心）
# ============================================================
def tune_random_forest(X, y):
    """GridSearchCV 调参 RF，返回最优参数"""
    print('\n--- RandomForest GridSearchCV ---')
    param_grid = {
        'n_estimators': [100, 200, 400],
        'max_depth': [5, 6, 7, 8],
        'min_samples_split': [4, 6, 8, 10],
        'min_samples_leaf': [2, 3, 4],
        'max_features': ['sqrt', 'log2'],
    }
    rf = RandomForestClassifier(random_state=42, n_jobs=-1)
    grid = GridSearchCV(rf, param_grid, cv=5, scoring='accuracy',
                        n_jobs=-1, verbose=0, refit=True)
    grid.fit(X, y)
    print(f'RF best CV score: {grid.best_score_:.6f}')
    print(f'RF best params:   {grid.best_params_}')
    return grid.best_estimator_, grid.best_params_


# ============================================================
# 3. 多模型 5 折 OOF + 集成
# ============================================================
def get_models(rf_params=None):
    """返回模型字典"""
    if rf_params is None:
        rf_params = {'n_estimators': 200, 'max_depth': 7, 'min_samples_split': 6,
                     'min_samples_leaf': 2, 'max_features': 'sqrt'}

    return {
        'lr': LogisticRegressionCV(Cs=10, cv=5, max_iter=2000, random_state=42),
        'rf': RandomForestClassifier(**rf_params, random_state=42, n_jobs=-1),
        'et': ExtraTreesClassifier(n_estimators=400, max_depth=8,
                                   min_samples_split=6, min_samples_leaf=2,
                                   random_state=42, n_jobs=-1),
        'gb': GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                         max_depth=4, random_state=42),
        'xgb': xgb.XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=3,
                                  min_child_weight=4, subsample=0.85,
                                  colsample_bytree=0.85, reg_alpha=0.3, reg_lambda=1.5,
                                  eval_metric='logloss', random_state=42,
                                  n_jobs=-1, verbosity=0),
        'lgb': lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03,
                                   num_leaves=24, max_depth=4,
                                   subsample=0.85, colsample_bytree=0.85,
                                   reg_alpha=0.2, reg_lambda=0.5,
                                   random_state=42, n_jobs=-1, verbosity=-1),
        'cat': CatBoostClassifier(iterations=400, learning_rate=0.03, depth=5,
                                  l2_leaf_reg=5, random_seed=42, verbose=False),
        'svc': SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=42),
    }


def cross_validate_all(X, y, X_test, models, n_splits=5):
    """5 折 OOF 预测"""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof = {k: np.zeros(len(X)) for k in models}
    test_pred = {k: np.zeros(len(X_test)) for k in models}

    # SVC/LR 需要标准化
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
        print(f'\n--- Fold {fold}/{n_splits} ---')
        for name, model in models.items():
            if name in ('lr', 'svc'):
                Xtr = X_scaled.iloc[tr_idx]
                Xva = X_scaled.iloc[va_idx]
                Xte = X_test_scaled
            else:
                Xtr = X.iloc[tr_idx]
                Xva = X.iloc[va_idx]
                Xte = X_test

            model.fit(Xtr, y.iloc[tr_idx])
            oof[name][va_idx] = model.predict_proba(Xva)[:, 1]
            test_pred[name] += model.predict_proba(Xte)[:, 1] / n_splits
            acc = accuracy_score(y.iloc[va_idx], (oof[name][va_idx] >= 0.5).astype(int))
            print(f'  {name.upper():4s}: {acc:.4f}')

    return oof, test_pred


def find_best_threshold(y, probs):
    best_t, best_s = 0.5, 0.0
    for t in np.arange(0.35, 0.66, 0.005):
        s = accuracy_score(y, (probs >= t).astype(int))
        if s > best_s:
            best_s = s
            best_t = float(t)
    return best_t, best_s


def find_best_weights(y, oof_dict, model_names):
    """暴力搜索最优权重（步长 0.05）"""
    from itertools import product
    steps = np.arange(0.0, 0.55, 0.05)
    best_score, best_w = 0.0, None
    n = len(model_names)
    for combo in product(steps, repeat=n):
        if abs(sum(combo) - 1.0) > 0.01:
            continue
        blended = sum(combo[i] * oof_dict[model_names[i]] for i in range(n))
        t, s = find_best_threshold(y, blended)
        if s > best_score:
            best_score = s
            best_w = combo
    return dict(zip(model_names, best_w)), best_score


# ============================================================
# 4. 主流程
# ============================================================
def main():
    print('=' * 70)
    print('Titanic v3 - GridSearch + 多模型集成冲榜版')
    print('=' * 70)

    # 加载数据
    train_raw = pd.read_csv(os.path.join(BASE_DIR, 'train.csv'))
    test_raw = pd.read_csv(os.path.join(BASE_DIR, 'test.csv'))
    test_ids = test_raw['PassengerId'].copy()

    # 特征工程
    X, X_test, feature_cols = build_features(train_raw, test_raw)
    y = train_raw['Survived'].astype(int)
    print(f'训练集: {X.shape}, 测试集: {X_test.shape}, 特征数: {len(feature_cols)}')

    # RF 调参
    best_rf, rf_params = tune_random_forest(X, y)

    # 多模型 5 折 OOF
    models = get_models(rf_params)
    oof, test_pred = cross_validate_all(X, y, X_test, models, n_splits=5)

    # 单模型 OOF 汇总
    print('\n' + '=' * 70)
    print('单模型 5 折 OOF 准确率:')
    print('=' * 70)
    model_scores = {}
    for name in models:
        s = accuracy_score(y, (oof[name] >= 0.5).astype(int))
        model_scores[name] = s
        print(f'  {name.upper():4s}: {s:.6f}')

    # 最优权重搜索（在 top 模型中搜）
    top_names = sorted(model_scores, key=model_scores.get, reverse=True)[:5]
    print(f'\n搜索权重（Top 5: {[n.upper() for n in top_names]}）...')
    best_weights, best_blend_score = find_best_weights(y, oof, top_names)
    print(f'最优权重: {best_weights}')
    print(f'最优混合 OOF 准确率: {best_blend_score:.6f}')

    blend_test = sum(best_weights[n] * test_pred[n] for n in top_names)
    best_t, _ = find_best_threshold(y, sum(best_weights[n] * oof[n] for n in top_names))
    print(f'最优阈值: {best_t:.3f}')

    # ---- 生成 3 种 submission ----
    submissions = {}

    # (a) 调参后的 RF 单模型
    best_rf.fit(X, y)
    pred_rf = best_rf.predict(X_test)
    submissions['rf'] = pred_rf

    # (b) 多模型最优加权集成
    pred_blend = (blend_test >= best_t).astype(int)
    submissions['blend'] = pred_blend

    # (c) 硬投票（所有模型 majority vote）
    all_preds = np.column_stack([(test_pred[n] >= 0.5).astype(int) for n in models])
    pred_vote = (all_preds.mean(axis=1) >= 0.5).astype(int)
    submissions['vote'] = pred_vote

    for tag, pred in submissions.items():
        path = os.path.join(OUTPUT_DIR, f'submission_v3_{tag}.csv')
        pd.DataFrame({'PassengerId': test_ids, 'Survived': pred}).to_csv(path, index=False)
        survive_n = pred.sum()
        print(f'[{tag.upper():5s}] 生还 {survive_n}/{len(pred)} ({survive_n/len(pred):.1%})  -> {path}')

    # CV 报告
    report_path = os.path.join(OUTPUT_DIR, 'cv_results_v3.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('Titanic v3 - GridSearch + multi-model ensemble\n')
        f.write('=' * 60 + '\n\n')
        f.write(f'RF best params: {rf_params}\n\n')
        f.write('OOF accuracy (5-fold):\n')
        for name in models:
            f.write(f'  {name.upper():4s}: {model_scores[name]:.6f}\n')
        f.write(f'\nBest blend weights (top 5): {best_weights}\n')
        f.write(f'Best blend OOF accuracy:    {best_blend_score:.6f}\n')
        f.write(f'Best threshold:             {best_t:.3f}\n')
    print(f'\nCV 报告: {report_path}')

    print('\n' + '=' * 70)
    print('完成！建议 3 个文件都提交 Kaggle 对比:')
    print('  1. submission_v3_rf.csv    (RF 调参单模型)')
    print('  2. submission_v3_blend.csv (最优加权集成)')
    print('  3. submission_v3_vote.csv  (多模型硬投票)')
    print('=' * 70)


if __name__ == '__main__':
    main()
