import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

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


def extract_title(df):
    df['Title'] = df['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
    title_mapping = {
        'Mr': 'Mr', 'Miss': 'Miss', 'Mrs': 'Mrs', 'Master': 'Master',
        'Mlle': 'Miss', 'Ms': 'Miss', 'Mme': 'Mrs',
        'Dr': 'Rare', 'Rev': 'Rare', 'Col': 'Rare', 'Major': 'Rare',
        'Countess': 'Rare', 'Lady': 'Rare', 'Jonkheer': 'Rare',
        'Don': 'Rare', 'Dona': 'Rare', 'Capt': 'Rare', 'Sir': 'Rare'
    }
    df['Title'] = df['Title'].map(title_mapping).fillna('Rare')
    return df


def create_family_features(df):
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    df['FamilySize_Group'] = pd.cut(
        df['FamilySize'], bins=[0, 1, 4, 11],
        labels=['Alone', 'Small', 'Large']
    )
    return df


def create_cabin_features(df):
    df['Has_Cabin'] = df['Cabin'].notnull().astype(int)
    df['Cabin_Deck'] = df['Cabin'].astype(str).str[0]
    df.loc[df['Cabin_Deck'] == 'n', 'Cabin_Deck'] = 'U'
    return df


def fill_missing_values(train, test):
    full = pd.concat([train, test], axis=0, sort=False).reset_index(drop=True)
    full['Age'] = full.groupby(['Pclass', 'Sex', 'Title'])['Age'].transform(
        lambda x: x.fillna(x.median())
    )
    full['Age'] = full['Age'].fillna(full['Age'].median())
    full['Fare'] = full.groupby('Pclass')['Fare'].transform(
        lambda x: x.fillna(x.median())
    )
    full['Fare'] = full['Fare'].fillna(full['Fare'].median())
    full['Embarked'] = full['Embarked'].fillna(full['Embarked'].mode()[0])

    train_filled = full.iloc[:len(train)].copy().reset_index(drop=True)
    test_filled = full.iloc[len(train):].copy().reset_index(drop=True)
    test_filled = test_filled.drop(columns=['Survived'])
    return train_filled, test_filled


def create_age_fare_groups(df):
    df['Age_Group'] = pd.cut(
        df['Age'], bins=[0, 12, 18, 35, 60, 100],
        labels=['Child', 'Teen', 'Adult', 'Middle', 'Senior']
    )
    df['Fare_Log'] = np.log1p(df['Fare'])
    df['Fare_Per_Person'] = df['Fare'] / df['FamilySize']
    df['Fare_Per_Person_Log'] = np.log1p(df['Fare_Per_Person'])
    return df


def create_family_survival_features(train, test):
    train['Surname'] = train['Name'].str.split(',').str[0]
    test['Surname'] = test['Name'].str.split(',').str[0]

    train['Family_Survival'] = 0.5
    test['Family_Survival'] = 0.5

    family_stats = train.groupby(['Surname', 'Fare'])['Survived'].agg(['mean', 'count'])
    family_stats = family_stats[family_stats['count'] >= 2]['mean']
    train['Family_Survival'] = train.apply(
        lambda row: family_stats.get((row['Surname'], row['Fare']), 0.5), axis=1
    )
    test['Family_Survival'] = test.apply(
        lambda row: family_stats.get((row['Surname'], row['Fare']), 0.5), axis=1
    )

    ticket_survival = train.groupby('Ticket')['Survived'].agg(['mean', 'count'])
    ticket_survival = ticket_survival[ticket_survival['count'] >= 2]['mean']
    train['Ticket_Survival'] = train['Ticket'].map(ticket_survival).fillna(0.5)
    test['Ticket_Survival'] = test['Ticket'].map(ticket_survival).fillna(0.5)

    return train, test


def create_interaction_features(df):
    df['Sex_Pclass'] = df['Sex'].astype(str) + '_' + df['Pclass'].astype(str)
    df['Title_Pclass'] = df['Title'].astype(str) + '_' + df['Pclass'].astype(str)
    df['Age_Pclass'] = df['Age'] * df['Pclass']
    df['Age_Squared'] = df['Age'] ** 2
    return df


def encode_categorical(train, test):
    cat_cols = [
        'Sex', 'Embarked', 'Title', 'Cabin_Deck',
        'FamilySize_Group', 'Age_Group',
        'Sex_Pclass', 'Title_Pclass'
    ]
    for col in cat_cols:
        le = LabelEncoder()
        full_vals = pd.concat([train[col].astype(str), test[col].astype(str)])
        le.fit(full_vals)
        train[col] = le.transform(train[col].astype(str))
        test[col] = le.transform(test[col].astype(str))
    return train, test


def feature_engineering(train, test):
    train = extract_title(train)
    test = extract_title(test)
    train = create_family_features(train)
    test = create_family_features(test)
    train = create_cabin_features(train)
    test = create_cabin_features(test)
    train, test = fill_missing_values(train, test)
    train = create_age_fare_groups(train)
    test = create_age_fare_groups(test)
    train, test = create_family_survival_features(train, test)
    train = create_interaction_features(train)
    test = create_interaction_features(test)
    train, test = encode_categorical(train, test)

    feature_cols = [
        'Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked',
        'Title', 'FamilySize', 'IsAlone', 'FamilySize_Group',
        'Has_Cabin', 'Cabin_Deck',
        'Age_Group', 'Fare_Log', 'Fare_Per_Person', 'Fare_Per_Person_Log',
        'Family_Survival', 'Ticket_Survival',
        'Sex_Pclass', 'Title_Pclass', 'Age_Pclass', 'Age_Squared'
    ]
    return train, test, feature_cols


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


def cross_validate_ensemble(X, y, X_test, n_splits=10):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    oof = {k: np.zeros(len(X)) for k in ['xgb', 'lgb', 'cat']}
    test_pred = {k: np.zeros(len(X_test)) for k in ['xgb', 'lgb', 'cat']}

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), start=1):
        print(f'--- Fold {fold}/{n_splits} ---')
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

        xgb_model = xgb.XGBClassifier(
            n_estimators=1200,
            learning_rate=0.02,
            max_depth=4,
            min_child_weight=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=1.0,
            objective='binary:logistic',
            eval_metric='logloss',
            random_state=RANDOM_SEED,
            n_jobs=-1,
            early_stopping_rounds=80,
            verbosity=0,
        )
        xgb_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        oof['xgb'][va_idx] = xgb_model.predict_proba(X_va)[:, 1]
        test_pred['xgb'] += xgb_model.predict_proba(X_test)[:, 1] / n_splits
        print(f"  XGB: {accuracy_score(y_va, (oof['xgb'][va_idx] >= 0.5).astype(int)):.4f}")

        lgb_model = lgb.LGBMClassifier(
            n_estimators=1200,
            learning_rate=0.02,
            num_leaves=31,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.3,
            reg_lambda=0.3,
            objective='binary',
            random_state=RANDOM_SEED,
            n_jobs=-1,
            verbosity=-1,
        )
        lgb_model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(80, verbose=False)],
        )
        oof['lgb'][va_idx] = lgb_model.predict_proba(X_va)[:, 1]
        test_pred['lgb'] += lgb_model.predict_proba(X_test)[:, 1] / n_splits
        print(f"  LGB: {accuracy_score(y_va, (oof['lgb'][va_idx] >= 0.5).astype(int)):.4f}")

        cat_model = CatBoostClassifier(
            iterations=1200,
            learning_rate=0.02,
            depth=6,
            l2_leaf_reg=3,
            random_seed=RANDOM_SEED,
            early_stopping_rounds=80,
            verbose=False,
        )
        cat_model.fit(X_tr, y_tr, eval_set=(X_va, y_va), verbose=False)
        oof['cat'][va_idx] = cat_model.predict_proba(X_va)[:, 1]
        test_pred['cat'] += cat_model.predict_proba(X_test)[:, 1] / n_splits
        print(f"  CAT: {accuracy_score(y_va, (oof['cat'][va_idx] >= 0.5).astype(int)):.4f}")

    model_scores = {}
    for name in ['xgb', 'lgb', 'cat']:
        model_scores[name] = accuracy_score(y, (oof[name] >= 0.5).astype(int))

    weights = {'xgb': 0.34, 'lgb': 0.33, 'cat': 0.33}
    ensemble_oof = sum(weights[k] * oof[k] for k in weights)
    ensemble_test = sum(weights[k] * test_pred[k] for k in weights)
    best_threshold, best_score = find_best_threshold(y, ensemble_oof)

    return {
        'oof': oof,
        'test_pred': test_pred,
        'model_scores': model_scores,
        'weights': weights,
        'ensemble_oof': ensemble_oof,
        'ensemble_test': ensemble_test,
        'best_threshold': best_threshold,
        'best_score': best_score,
    }


def save_outputs(test_ids, result):
    final_pred = (result['ensemble_test'] >= result['best_threshold']).astype(int)

    submission_path = os.path.join(OUTPUT_DIR, 'submission_3models.csv')
    pd.DataFrame({
        'PassengerId': test_ids,
        'Survived': final_pred,
    }).to_csv(submission_path, index=False)

    report_path = os.path.join(OUTPUT_DIR, 'cv_results_3models.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('Kaggle Titanic - 3 models (XGB + LGB + CAT)\n')
        f.write('=' * 60 + '\n')
        for name, score in result['model_scores'].items():
            f.write(f'{name.upper():4s}: {score:.6f}\n')
        f.write('\n')
        f.write(f"Best threshold: {result['best_threshold']:.2f}\n")
        f.write(f"Ensemble OOF accuracy: {result['best_score']:.6f}\n")
        f.write(f"Predicted survivors: {final_pred.sum()} / {len(final_pred)} ({final_pred.mean():.2%})\n")
        f.write('\nWeights:\n')
        for name, weight in result['weights'].items():
            f.write(f'  {name}: {weight}\n')

    print(f'Submission saved: {submission_path}')
    print(f'Report saved: {report_path}')
    print(f"Best threshold: {result['best_threshold']:.2f}")
    print(f"Ensemble OOF accuracy: {result['best_score']:.6f}")
    print(f'Predicted survivors: {final_pred.sum()} / {len(final_pred)} ({final_pred.mean():.2%})')
    return submission_path, report_path


def main():
    print('=' * 70)
    print('Titanic 3-model ensemble: XGBoost + LightGBM + CatBoost')
    print('=' * 70)

    train, test = load_data()
    test_ids = test['PassengerId'].copy()
    train, test, feature_cols = feature_engineering(train, test)

    X = train[feature_cols].astype(float)
    y = train['Survived'].astype(int)
    X_test = test[feature_cols].astype(float)

    print(f'Train shape: {X.shape}, Test shape: {X_test.shape}')
    result = cross_validate_ensemble(X, y, X_test, n_splits=10)
    save_outputs(test_ids, result)


if __name__ == '__main__':
    main()
