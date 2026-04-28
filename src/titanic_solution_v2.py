"""
Kaggle Titanic 竞赛稳健冲榜版（leak-free）
目标：提升 Public LB，避免本地 CV 虚高
"""

import os
import warnings
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline

import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

warnings.filterwarnings('ignore')

BASE_DIR = r'C:\Users\zy-user\Desktop\kaggle竞赛\titanic'
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)
RANDOM_SEED = 42


def load_data():
    train = pd.read_csv(os.path.join(BASE_DIR, 'train.csv'))
    test = pd.read_csv(os.path.join(BASE_DIR, 'test.csv'))
    return train, test


def get_title(name):
    match = re.search(r' ([A-Za-z]+)\.', name)
    title = match.group(1) if match else 'Rare'
    mapping = {
        'Mr': 'Mr', 'Miss': 'Miss', 'Mrs': 'Mrs', 'Master': 'Master',
        'Mlle': 'Miss', 'Ms': 'Miss', 'Mme': 'Mrs',
        'Dr': 'Officer', 'Rev': 'Officer', 'Col': 'Officer', 'Major': 'Officer',
        'Capt': 'Officer', 'Sir': 'Royalty', 'Don': 'Royalty', 'Lady': 'Royalty',
        'Countess': 'Royalty', 'Jonkheer': 'Royalty', 'Dona': 'Royalty'
    }
    return mapping.get(title, 'Rare')


def clean_ticket_prefix(ticket):
    ticket = str(ticket).replace('.', '').replace('/', '').strip()
    parts = ticket.split()
    if len(parts) == 1:
        return 'NONE'
    prefix = ''.join([p for p in parts[:-1] if not p.isdigit()])
    prefix = prefix.upper()
    return prefix if prefix else 'NONE'


def build_features(train, test):
    full = pd.concat([train, test], axis=0, sort=False).reset_index(drop=True)

    # 基础文本特征
    full['Title'] = full['Name'].apply(get_title)
    full['Surname'] = full['Name'].str.split(',').str[0]
    full['NameLength'] = full['Name'].str.len()
    full['TicketPrefix'] = full['Ticket'].apply(clean_ticket_prefix)
    full['TicketGroupSize'] = full.groupby('Ticket')['Ticket'].transform('count')

    # 家庭特征
    full['FamilySize'] = full['SibSp'] + full['Parch'] + 1
    full['IsAlone'] = (full['FamilySize'] == 1).astype(int)
    full['FamilySizeBin'] = pd.cut(
        full['FamilySize'],
        bins=[0, 1, 4, 7, 20],
        labels=['solo', 'small', 'medium', 'large']
    )

    # Cabin 特征
    full['HasCabin'] = full['Cabin'].notnull().astype(int)
    full['CabinDeck'] = full['Cabin'].astype(str).str[0]
    full.loc[full['CabinDeck'] == 'n', 'CabinDeck'] = 'U'
    full['CabinCount'] = full['Cabin'].fillna('').apply(lambda x: len(str(x).split()) if x else 0)

    # 缺失值填充
    full['Embarked'] = full['Embarked'].fillna(full['Embarked'].mode()[0])
    full['Fare'] = full.groupby('Pclass')['Fare'].transform(lambda s: s.fillna(s.median()))
    full['Fare'] = full['Fare'].fillna(full['Fare'].median())

    # 按 Sex + Pclass + Title 填 Age
    full['Age'] = full.groupby(['Sex', 'Pclass', 'Title'])['Age'].transform(lambda s: s.fillna(s.median()))
    full['Age'] = full['Age'].fillna(full['Age'].median())

    # 数值衍生
    full['FareLog'] = np.log1p(full['Fare'])
    full['FarePerPerson'] = full['Fare'] / full['FamilySize']
    full['FarePerPersonLog'] = np.log1p(full['FarePerPerson'])
    full['AgeBin'] = pd.cut(full['Age'], bins=[0, 12, 18, 35, 60, 100], labels=['child', 'teen', 'adult', 'middle', 'senior'])
    full['FareBin'] = pd.qcut(full['Fare'], 4, labels=['low', 'mid', 'high', 'very_high'])
    full['AgeClass'] = full['Age'] * full['Pclass']
    full['FareClass'] = full['Fare'] * full['Pclass']

    # 交互类别特征
    full['SexPclass'] = full['Sex'].astype(str) + '_' + full['Pclass'].astype(str)
    full['TitlePclass'] = full['Title'].astype(str) + '_' + full['Pclass'].astype(str)
    full['EmbarkedPclass'] = full['Embarked'].astype(str) + '_' + full['Pclass'].astype(str)

    # 丢掉原始高噪声列
    drop_cols = ['Name', 'Ticket', 'Cabin', 'PassengerId', 'Surname']
    model_df = full.drop(columns=drop_cols)

    # one-hot
    cat_cols = model_df.select_dtypes(include=['object', 'category']).columns.tolist()
    model_df = pd.get_dummies(model_df, columns=cat_cols, drop_first=False)

    train_feat = model_df.iloc[:len(train)].copy().reset_index(drop=True)
    test_feat = model_df.iloc[len(train):].copy().reset_index(drop=True)
    test_feat = test_feat.drop(columns=['Survived'])

    feature_cols = [c for c in train_feat.columns if c != 'Survived']
    return train_feat, test_feat, feature_cols


def get_models():
    return {
        'lr': Pipeline([
            ('scaler', StandardScaler()),
            ('model', LogisticRegression(C=0.5, max_iter=2000, random_state=RANDOM_SEED))
        ]),
        'rf': RandomForestClassifier(
            n_estimators=800, max_depth=7, min_samples_split=8,
            min_samples_leaf=3, max_features='sqrt', random_state=RANDOM_SEED, n_jobs=-1
        ),
        'et': ExtraTreesClassifier(
            n_estimators=800, max_depth=8, min_samples_split=8,
            min_samples_leaf=2, max_features='sqrt', random_state=RANDOM_SEED, n_jobs=-1
        ),
        'gb': GradientBoostingClassifier(
            n_estimators=300, learning_rate=0.03, max_depth=3, random_state=RANDOM_SEED
        ),
        'xgb': xgb.XGBClassifier(
            n_estimators=600, learning_rate=0.02, max_depth=3,
            min_child_weight=3, subsample=0.85, colsample_bytree=0.85,
            reg_alpha=0.5, reg_lambda=1.5,
            objective='binary:logistic', eval_metric='logloss',
            random_state=RANDOM_SEED, n_jobs=-1, verbosity=0
        ),
        'lgb': lgb.LGBMClassifier(
            n_estimators=600, learning_rate=0.02, num_leaves=24,
            max_depth=4, min_child_samples=20,
            subsample=0.85, colsample_bytree=0.85,
            reg_alpha=0.2, reg_lambda=0.5,
            objective='binary', random_state=RANDOM_SEED, n_jobs=-1, verbosity=-1
        ),
        'cat': CatBoostClassifier(
            iterations=600, learning_rate=0.02, depth=5,
            l2_leaf_reg=5, random_seed=RANDOM_SEED, verbose=False
        )
    }


def find_best_threshold(y_true, pred_prob):
    best_threshold = 0.5
    best_score = 0.0
    for threshold in np.arange(0.35, 0.66, 0.01):
        pred = (pred_prob >= threshold).astype(int)
        score = accuracy_score(y_true, pred)
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold, best_score


def cross_validate_and_predict(X, y, X_test, n_splits=10):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    models = get_models()

    oof = {name: np.zeros(len(X)) for name in models}
    test_pred = {name: np.zeros(len(X_test)) for name in models}

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), start=1):
        print(f'--- Fold {fold}/{n_splits} ---')
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

        for name, model in models.items():
            model.fit(X_tr, y_tr)
            oof[name][va_idx] = model.predict_proba(X_va)[:, 1]
            test_pred[name] += model.predict_proba(X_test)[:, 1] / n_splits
            fold_acc = accuracy_score(y_va, (oof[name][va_idx] >= 0.5).astype(int))
            print(f'  {name.upper():4s}: {fold_acc:.4f}')

    # 先打印单模型 OOF
    print('\n单模型 OOF 准确率:')
    model_scores = {}
    for name in models:
        score = accuracy_score(y, (oof[name] >= 0.5).astype(int))
        model_scores[name] = score
        print(f'  {name.upper():4s}: {score:.6f}')

    # 稳健加权，偏向泛化更好的线性/树模型
    weights = {
        'lr': 0.16,
        'rf': 0.12,
        'et': 0.16,
        'gb': 0.12,
        'xgb': 0.14,
        'lgb': 0.14,
        'cat': 0.16,
    }

    ensemble_oof = sum(weights[name] * oof[name] for name in weights)
    ensemble_test = sum(weights[name] * test_pred[name] for name in weights)
    best_threshold, best_score = find_best_threshold(y, ensemble_oof)

    print(f'\n集成最佳阈值: {best_threshold:.2f}')
    print(f'集成 OOF 准确率: {best_score:.6f}')

    return {
        'oof': oof,
        'test_pred': test_pred,
        'ensemble_oof': ensemble_oof,
        'ensemble_test': ensemble_test,
        'best_threshold': best_threshold,
        'best_score': best_score,
        'weights': weights,
        'model_scores': model_scores,
    }


def plot_top_features(X, y):
    model = xgb.XGBClassifier(
        n_estimators=300, learning_rate=0.03, max_depth=3,
        random_state=RANDOM_SEED, eval_metric='logloss', verbosity=0
    )
    model.fit(X, y)
    importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False).head(25)

    plt.figure(figsize=(10, 9))
    plt.barh(importance['feature'][::-1], importance['importance'][::-1], color='slateblue')
    plt.title('Titanic v2 Feature Importance Top 25')
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, 'feature_importance_v2.png')
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f'特征重要性图已保存: {out_path}')


def save_outputs(test_ids, result):
    final_pred = (result['ensemble_test'] >= result['best_threshold']).astype(int)

    submission_path = os.path.join(OUTPUT_DIR, 'submission_v2.csv')
    pd.DataFrame({
        'PassengerId': test_ids,
        'Survived': final_pred
    }).to_csv(submission_path, index=False)

    report_path = os.path.join(OUTPUT_DIR, 'cv_results_v2.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('Kaggle Titanic v2 (leak-free)\n')
        f.write('=' * 60 + '\n')
        for name, score in result['model_scores'].items():
            f.write(f'{name.upper():4s}: {score:.6f}\n')
        f.write('\n')
        f.write(f"Best threshold: {result['best_threshold']:.2f}\n")
        f.write(f"Ensemble OOF accuracy: {result['best_score']:.6f}\n")
        f.write(f"Predicted survivors: {final_pred.sum()} / {len(final_pred)} ({final_pred.mean():.2%})\n")
        f.write('\nWeights:\n')
        for name, w in result['weights'].items():
            f.write(f'  {name}: {w}\n')

    print(f'提交文件已保存: {submission_path}')
    print(f'CV报告已保存: {report_path}')
    print(f'预测生还人数: {final_pred.sum()} / {len(final_pred)} ({final_pred.mean():.2%})')


def main():
    print('=' * 70)
    print('Titanic v2：稳健冲榜版（leak-free）')
    print('=' * 70)

    train, test = load_data()
    test_ids = test['PassengerId'].copy()
    train_feat, test_feat, feature_cols = build_features(train, test)

    X = train_feat[feature_cols].astype(float)
    y = train_feat['Survived'].astype(int)
    X_test = test_feat[feature_cols].astype(float)

    print(f'训练样本: {X.shape}, 测试样本: {X_test.shape}')
    print(f'特征数: {len(feature_cols)}')

    plot_top_features(X, y)
    result = cross_validate_and_predict(X, y, X_test, n_splits=10)
    save_outputs(test_ids, result)

    print('\n完成。建议优先提交 output/submission_v2.csv')


if __name__ == '__main__':
    main()
