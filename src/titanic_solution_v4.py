"""
Titanic v4 - 贴近 ahmedbesbes 0.8134 原方案
============================================
目标：复刻其核心逻辑，而不是继续堆复杂融合

核心路线：
1. Title 6分组
2. Age 按 Sex + Pclass + Title 填充（只用训练集统计）
3. Embarked / Cabin / Ticket / Pclass 做 dummy
4. FamilySize + Singleton + SmallFamily + LargeFamily
5. RandomForest 做 SelectFromModel 选特征
6. 4模型平均概率：LogReg + LogRegCV + RF + GradientBoosting
7. 同时输出 gridsearch_rf 和 avg4 两个 submission
"""

import os
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

warnings.filterwarnings('ignore')
np.random.seed(42)

BASE_DIR = r'C:\Users\zy-user\Desktop\kaggle竞赛\titanic'
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)

TITLE_DICTIONARY = {
    'Capt': 'Officer', 'Col': 'Officer', 'Major': 'Officer', 'Jonkheer': 'Royalty',
    'Don': 'Royalty', 'Sir': 'Royalty', 'Dr': 'Officer', 'Rev': 'Officer',
    'the Countess': 'Royalty', 'Dona': 'Royalty', 'Mme': 'Mrs', 'Mlle': 'Miss',
    'Ms': 'Mrs', 'Mr': 'Mr', 'Mrs': 'Mrs', 'Miss': 'Miss', 'Master': 'Master', 'Lady': 'Royalty'
}


def get_combined_data():
    train = pd.read_csv(os.path.join(BASE_DIR, 'train.csv'))
    test = pd.read_csv(os.path.join(BASE_DIR, 'test.csv'))
    targets = train['Survived'].copy()
    train = train.drop(columns=['Survived'])
    combined = pd.concat([train, test], axis=0, ignore_index=True)
    combined = combined.drop(columns=['PassengerId'])
    return combined, targets, test['PassengerId'].copy()


def get_titles(combined):
    combined['Title'] = combined['Name'].map(lambda name: name.split(',')[1].split('.')[0].strip())
    combined['Title'] = combined['Title'].map(TITLE_DICTIONARY)
    combined['Title'] = combined['Title'].fillna('Rare')
    return combined


def process_age(combined):
    grouped_train = combined.iloc[:891].groupby(['Sex', 'Pclass', 'Title'])
    grouped_median_train = grouped_train.median(numeric_only=True).reset_index()[['Sex', 'Pclass', 'Title', 'Age']]

    def fill_age(row):
        if pd.notna(row['Age']):
            return row['Age']
        condition = (
            (grouped_median_train['Sex'] == row['Sex']) &
            (grouped_median_train['Title'] == row['Title']) &
            (grouped_median_train['Pclass'] == row['Pclass'])
        )
        values = grouped_median_train[condition]['Age'].values
        if len(values) > 0:
            return values[0]
        return grouped_median_train['Age'].median()

    combined['Age'] = combined.apply(fill_age, axis=1)
    return combined


def process_names(combined):
    title_dummies = pd.get_dummies(combined['Title'], prefix='Title')
    combined = pd.concat([combined, title_dummies], axis=1)
    combined = combined.drop(columns=['Name', 'Title'])
    return combined


def process_fares(combined):
    combined['Fare'] = combined['Fare'].fillna(combined.iloc[:891]['Fare'].mean())
    return combined


def process_embarked(combined):
    combined['Embarked'] = combined['Embarked'].fillna('S')
    embarked_dummies = pd.get_dummies(combined['Embarked'], prefix='Embarked')
    combined = pd.concat([combined, embarked_dummies], axis=1)
    combined = combined.drop(columns=['Embarked'])
    return combined


def process_cabin(combined):
    combined['Cabin'] = combined['Cabin'].fillna('U')
    combined['Cabin'] = combined['Cabin'].map(lambda c: c[0])
    cabin_dummies = pd.get_dummies(combined['Cabin'], prefix='Cabin')
    combined = pd.concat([combined, cabin_dummies], axis=1)
    combined = combined.drop(columns=['Cabin'])
    return combined


def process_sex(combined):
    combined['Sex'] = combined['Sex'].map({'male': 1, 'female': 0})
    return combined


def process_pclass(combined):
    pclass_dummies = pd.get_dummies(combined['Pclass'], prefix='Pclass')
    combined = pd.concat([combined, pclass_dummies], axis=1)
    combined = combined.drop(columns=['Pclass'])
    return combined


def process_ticket(combined):
    def clean_ticket(ticket):
        ticket = ticket.replace('.', '').replace('/', '')
        ticket = ticket.split()
        ticket = [t.strip() for t in ticket]
        ticket = [t for t in ticket if not t.isdigit()]
        if len(ticket) > 0:
            return ticket[0]
        return 'XXX'

    combined['Ticket'] = combined['Ticket'].map(clean_ticket)
    ticket_dummies = pd.get_dummies(combined['Ticket'], prefix='Ticket')
    combined = pd.concat([combined, ticket_dummies], axis=1)
    combined = combined.drop(columns=['Ticket'])
    return combined


def process_family(combined):
    combined['FamilySize'] = combined['Parch'] + combined['SibSp'] + 1
    combined['Singleton'] = combined['FamilySize'].map(lambda s: 1 if s == 1 else 0)
    combined['SmallFamily'] = combined['FamilySize'].map(lambda s: 1 if 2 <= s <= 4 else 0)
    combined['LargeFamily'] = combined['FamilySize'].map(lambda s: 1 if s >= 5 else 0)
    return combined


def build_features():
    combined, targets, test_ids = get_combined_data()
    combined = get_titles(combined)
    combined = process_age(combined)
    combined = process_names(combined)
    combined = process_fares(combined)
    combined = process_embarked(combined)
    combined = process_cabin(combined)
    combined = process_sex(combined)
    combined = process_pclass(combined)
    combined = process_ticket(combined)
    combined = process_family(combined)

    train = combined.iloc[:891].copy()
    test = combined.iloc[891:].copy().reset_index(drop=True)
    return train, test, targets.values, test_ids


def compute_score(clf, X, y, scoring='accuracy'):
    return np.mean(cross_val_score(clf, X, y, cv=5, scoring=scoring))


def tune_rf(train, targets):
    parameter_grid = {
        'max_depth': [4, 6, 8],
        'n_estimators': [50, 100, 200],
        'max_features': ['sqrt', 'log2'],
        'min_samples_split': [2, 3, 10],
        'min_samples_leaf': [1, 3, 10],
        'bootstrap': [True, False],
    }
    forest = RandomForestClassifier(random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid_search = GridSearchCV(
        forest,
        scoring='accuracy',
        param_grid=parameter_grid,
        cv=cv,
        n_jobs=-1,
        verbose=0,
        refit=True,
    )
    grid_search.fit(train, targets)
    return grid_search.best_estimator_, grid_search.best_score_, grid_search.best_params_


def evaluate_and_predict(train, test, targets):
    # 1) RF 用于特征选择
    selector_rf = RandomForestClassifier(n_estimators=50, max_features='sqrt', random_state=42)
    selector_rf.fit(train, targets)
    selector = SelectFromModel(selector_rf, prefit=True)
    train_reduced = selector.transform(train)
    test_reduced = selector.transform(test)

    print(f'原始特征数: {train.shape[1]}')
    print(f'SelectFromModel 后特征数: {train_reduced.shape[1]}')

    # 2) 4 个模型，贴近原仓库
    logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=42))
    logreg_cv = make_pipeline(StandardScaler(), LogisticRegressionCV(cv=5, max_iter=2000, random_state=42))
    rf = RandomForestClassifier(random_state=42)
    gboost = GradientBoostingClassifier(random_state=42)
    models = [logreg, logreg_cv, rf, gboost]
    model_names = ['logreg', 'logreg_cv', 'rf', 'gboost']

    print('\n4模型 5折CV（reduced features）:')
    scores = {}
    for name, model in zip(model_names, models):
        score = compute_score(model, train_reduced, targets, scoring='accuracy')
        scores[name] = score
        print(f'  {name:10s}: {score:.6f}')

    # 3) 原风格 avg4 提交
    trained_models = []
    for model in models:
        model.fit(train_reduced, targets)
        trained_models.append(model)

    predictions = []
    for model in trained_models:
        predictions.append(model.predict_proba(test_reduced)[:, 1])
    predictions_df = pd.DataFrame(predictions).T
    predictions_df['out'] = predictions_df.mean(axis=1)
    avg4_pred = (predictions_df['out'] >= 0.5).astype(int).values

    # 4) 调参 RF 提交
    best_rf, best_score, best_params = tune_rf(train_reduced, targets)
    rf_pred = best_rf.predict(test_reduced).astype(int)

    return {
        'selector': selector,
        'train_reduced_shape': train_reduced.shape,
        'scores': scores,
        'avg4_pred': avg4_pred,
        'best_rf': best_rf,
        'best_rf_score': best_score,
        'best_rf_params': best_params,
        'rf_pred': rf_pred,
    }


def main():
    print('=' * 70)
    print('Titanic v4 - 对齐 0.8134 GitHub 原方案')
    print('=' * 70)

    train, test, targets, test_ids = build_features()
    print(f'训练集: {train.shape}, 测试集: {test.shape}')

    result = evaluate_and_predict(train, test, targets)

    # 输出 submission
    avg4_path = os.path.join(OUTPUT_DIR, 'submission_v4_avg4.csv')
    rf_path = os.path.join(OUTPUT_DIR, 'submission_v4_gridsearch_rf.csv')

    pd.DataFrame({'PassengerId': test_ids, 'Survived': result['avg4_pred']}).to_csv(avg4_path, index=False)
    pd.DataFrame({'PassengerId': test_ids, 'Survived': result['rf_pred']}).to_csv(rf_path, index=False)

    # 报告
    report_path = os.path.join(OUTPUT_DIR, 'cv_results_v4.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('Titanic v4 - aligned with ahmedbesbes 0.8134\n')
        f.write('=' * 60 + '\n')
        f.write(f"Original train shape: {train.shape}\n")
        f.write(f"Reduced train shape:  {result['train_reduced_shape']}\n\n")
        f.write('4-model CV scores (reduced features):\n')
        for k, v in result['scores'].items():
            f.write(f'  {k}: {v:.6f}\n')
        f.write('\n')
        f.write(f"GridSearch RF best score:  {result['best_rf_score']:.6f}\n")
        f.write(f"GridSearch RF best params: {result['best_rf_params']}\n")

    print('\n4模型 reduced-CV 分数:')
    for k, v in result['scores'].items():
        print(f'  {k:10s}: {v:.6f}')
    print(f"\nGridSearch RF best score:  {result['best_rf_score']:.6f}")
    print(f"GridSearch RF best params: {result['best_rf_params']}")
    print(f"\nAVG4 文件: {avg4_path}")
    print(f"RF 文件:   {rf_path}")
    print(f"报告文件:  {report_path}")
    print('\n建议先传: submission_v4_avg4.csv，再传 submission_v4_gridsearch_rf.csv')


if __name__ == '__main__':
    main()
