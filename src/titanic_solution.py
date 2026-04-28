"""
Kaggle Titanic 竞赛高准确率解决方案
========================================
目标：Top 10%（准确率 > 0.80）

核心策略：
1. 分层特征工程（基础 → 衍生 → 高级）
2. 多模型集成（XGBoost + LightGBM + CatBoost + RandomForest）
3. 10折交叉验证（StratifiedKFold）
4. 加权平均集成
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

warnings.filterwarnings('ignore')

# ============================================================
# 路径配置
# ============================================================
BASE_DIR = r'C:\Users\zy-user\Desktop\kaggle竞赛\titanic'
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_SEED = 42


# ============================================================
# 模块1：数据加载
# ============================================================
def load_data():
    """加载训练集和测试集"""
    print("=" * 70)
    print("【模块1】数据加载")
    print("=" * 70)
    train = pd.read_csv(os.path.join(BASE_DIR, 'train.csv'))
    test = pd.read_csv(os.path.join(BASE_DIR, 'test.csv'))
    print(f"训练集: {train.shape}, 测试集: {test.shape}")
    print(f"训练集生存率: {train['Survived'].mean():.4f}")
    print(f"\n缺失值统计:")
    miss = pd.concat([train.isnull().sum(), test.isnull().sum()], axis=1)
    miss.columns = ['train_miss', 'test_miss']
    print(miss[(miss['train_miss'] > 0) | (miss['test_miss'] > 0)])
    return train, test


# ============================================================
# 模块2：特征工程
# ============================================================
def extract_title(df):
    """从 Name 提取 Title 并分组"""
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
    """创建家庭规模相关特征"""
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    df['FamilySize_Group'] = pd.cut(
        df['FamilySize'], bins=[0, 1, 4, 11],
        labels=['Alone', 'Small', 'Large']
    )
    return df


def create_cabin_features(df):
    """处理 Cabin：提取首字母 + 是否有船舱"""
    df['Has_Cabin'] = df['Cabin'].notnull().astype(int)
    df['Cabin_Deck'] = df['Cabin'].astype(str).str[0]
    df.loc[df['Cabin_Deck'] == 'n', 'Cabin_Deck'] = 'U'  # nan -> Unknown
    return df


def fill_missing_values(train, test):
    """填充缺失值"""
    full = pd.concat([train, test], axis=0, sort=False).reset_index(drop=True)

    # Age：按 Pclass + Sex + Title 分组中位数填充
    full['Age'] = full.groupby(['Pclass', 'Sex', 'Title'])['Age'].transform(
        lambda x: x.fillna(x.median())
    )
    full['Age'] = full['Age'].fillna(full['Age'].median())

    # Fare：按 Pclass 分组中位数填充
    full['Fare'] = full.groupby('Pclass')['Fare'].transform(
        lambda x: x.fillna(x.median())
    )
    full['Fare'] = full['Fare'].fillna(full['Fare'].median())

    # Embarked：众数填充
    full['Embarked'] = full['Embarked'].fillna(full['Embarked'].mode()[0])

    # 拆分回训练集和测试集，并重置索引避免后续 loc 赋值错位
    train_filled = full.iloc[:len(train)].copy().reset_index(drop=True)
    test_filled = full.iloc[len(train):].copy().reset_index(drop=True)
    test_filled = test_filled.drop(columns=['Survived'])
    return train_filled, test_filled


def create_age_fare_groups(df):
    """年龄分组和票价分箱"""
    df['Age_Group'] = pd.cut(
        df['Age'], bins=[0, 12, 18, 35, 60, 100],
        labels=['Child', 'Teen', 'Adult', 'Middle', 'Senior']
    )
    df['Fare_Log'] = np.log1p(df['Fare'])
    df['Fare_Per_Person'] = df['Fare'] / df['FamilySize']
    df['Fare_Per_Person_Log'] = np.log1p(df['Fare_Per_Person'])
    return df


def create_family_survival_features(train, test):
    """创建家庭/票号生存率特征（最强特征之一）"""
    train['Surname'] = train['Name'].str.split(',').str[0]
    test['Surname'] = test['Name'].str.split(',').str[0]

    # 默认 0.5（未知）
    train['Family_Survival'] = 0.5
    test['Family_Survival'] = 0.5

    # 仅用训练集统计，避免标签泄露
    family_stats = train.groupby(['Surname', 'Fare'])['Survived'].agg(['mean', 'count'])
    family_stats = family_stats[family_stats['count'] >= 2]['mean']
    train['Family_Survival'] = train.apply(
        lambda row: family_stats.get((row['Surname'], row['Fare']), 0.5), axis=1
    )
    test['Family_Survival'] = test.apply(
        lambda row: family_stats.get((row['Surname'], row['Fare']), 0.5), axis=1
    )

    # Ticket 生存率（独立特征）
    ticket_survival = train.groupby('Ticket')['Survived'].agg(['mean', 'count'])
    ticket_survival = ticket_survival[ticket_survival['count'] >= 2]['mean']
    train['Ticket_Survival'] = train['Ticket'].map(ticket_survival).fillna(0.5)
    test['Ticket_Survival'] = test['Ticket'].map(ticket_survival).fillna(0.5)

    return train, test


def create_interaction_features(df):
    """创建交互特征"""
    df['Sex_Pclass'] = df['Sex'].astype(str) + '_' + df['Pclass'].astype(str)
    df['Title_Pclass'] = df['Title'].astype(str) + '_' + df['Pclass'].astype(str)
    df['Age_Pclass'] = df['Age'] * df['Pclass']
    df['Age_Squared'] = df['Age'] ** 2
    return df


def encode_categorical(train, test):
    """对类别特征做 LabelEncoder"""
    cat_cols = ['Sex', 'Embarked', 'Title', 'Cabin_Deck',
                'FamilySize_Group', 'Age_Group',
                'Sex_Pclass', 'Title_Pclass']
    for col in cat_cols:
        le = LabelEncoder()
        full_vals = pd.concat([train[col].astype(str), test[col].astype(str)])
        le.fit(full_vals)
        train[col] = le.transform(train[col].astype(str))
        test[col] = le.transform(test[col].astype(str))
    return train, test


def feature_engineering(train, test):
    """完整特征工程流程"""
    print("\n" + "=" * 70)
    print("【模块2】特征工程")
    print("=" * 70)

    # 1. 提取 Title
    train = extract_title(train)
    test = extract_title(test)
    print("[OK] Title 特征已创建")

    # 2. 家庭特征
    train = create_family_features(train)
    test = create_family_features(test)
    print("[OK] 家庭特征已创建")

    # 3. Cabin 特征
    train = create_cabin_features(train)
    test = create_cabin_features(test)
    print("[OK] Cabin 特征已创建")

    # 4. 缺失值填充
    train, test = fill_missing_values(train, test)
    print("[OK] 缺失值已填充")

    # 5. 年龄分组、票价变换
    train = create_age_fare_groups(train)
    test = create_age_fare_groups(test)
    print("[OK] 年龄/票价特征已创建")

    # 6. 家庭生存率（关键特征）
    train, test = create_family_survival_features(train, test)
    print("[OK] 家庭生存率特征已创建（核心特征）")

    # 7. 交互特征
    train = create_interaction_features(train)
    test = create_interaction_features(test)
    print("[OK] 交互特征已创建")

    # 8. 类别编码
    train, test = encode_categorical(train, test)
    print("[OK] 类别特征已编码")

    # 选择最终特征
    feature_cols = [
        'Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked',
        'Title', 'FamilySize', 'IsAlone', 'FamilySize_Group',
        'Has_Cabin', 'Cabin_Deck',
        'Age_Group', 'Fare_Log', 'Fare_Per_Person', 'Fare_Per_Person_Log',
        'Family_Survival', 'Ticket_Survival',
        'Sex_Pclass', 'Title_Pclass', 'Age_Pclass', 'Age_Squared'
    ]
    print(f"\n最终特征数: {len(feature_cols)}")
    print(f"特征列表: {feature_cols}")
    return train, test, feature_cols


# ============================================================
# 模块3：模型训练 + 10折交叉验证集成
# ============================================================
def cross_validate_ensemble(X, y, X_test, n_splits=10):
    """
    10折交叉验证 + 4模型加权集成
    返回：oof预测、测试集预测、CV分数
    """
    print("\n" + "=" * 70)
    print(f"【模块3】{n_splits}折交叉验证 + 多模型集成")
    print("=" * 70)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)

    # 各模型的 OOF 和 测试集预测
    oof = {k: np.zeros(len(X)) for k in ['xgb', 'lgb', 'cat', 'rf']}
    test_pred = {k: np.zeros(len(X_test)) for k in ['xgb', 'lgb', 'cat', 'rf']}

    fold_scores = {k: [] for k in ['xgb', 'lgb', 'cat', 'rf', 'ensemble']}

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
        print(f"\n--- Fold {fold + 1}/{n_splits} ---")
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

        # XGBoost
        xgb_model = xgb.XGBClassifier(
            n_estimators=2000, learning_rate=0.01, max_depth=4,
            min_child_weight=6, subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.5, reg_lambda=1.0,
            objective='binary:logistic', eval_metric='logloss',
            random_state=RANDOM_SEED, n_jobs=-1,
            early_stopping_rounds=100, verbosity=0
        )
        xgb_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        oof['xgb'][va_idx] = xgb_model.predict_proba(X_va)[:, 1]
        test_pred['xgb'] += xgb_model.predict_proba(X_test)[:, 1] / n_splits

        # LightGBM
        lgb_model = lgb.LGBMClassifier(
            n_estimators=2000, learning_rate=0.01, num_leaves=31,
            max_depth=5, subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.3, reg_lambda=0.3,
            objective='binary', random_state=RANDOM_SEED,
            n_jobs=-1, verbosity=-1
        )
        lgb_model.fit(
            X_tr, y_tr, eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(100, verbose=False)]
        )
        oof['lgb'][va_idx] = lgb_model.predict_proba(X_va)[:, 1]
        test_pred['lgb'] += lgb_model.predict_proba(X_test)[:, 1] / n_splits

        # CatBoost
        cat_model = CatBoostClassifier(
            iterations=2000, learning_rate=0.01, depth=6,
            l2_leaf_reg=3, random_seed=RANDOM_SEED,
            early_stopping_rounds=100, verbose=False
        )
        cat_model.fit(X_tr, y_tr, eval_set=(X_va, y_va), verbose=False)
        oof['cat'][va_idx] = cat_model.predict_proba(X_va)[:, 1]
        test_pred['cat'] += cat_model.predict_proba(X_test)[:, 1] / n_splits

        # RandomForest
        rf_model = RandomForestClassifier(
            n_estimators=500, max_depth=8, min_samples_split=10,
            min_samples_leaf=4, max_features='sqrt',
            random_state=RANDOM_SEED, n_jobs=-1
        )
        rf_model.fit(X_tr, y_tr)
        oof['rf'][va_idx] = rf_model.predict_proba(X_va)[:, 1]
        test_pred['rf'] += rf_model.predict_proba(X_test)[:, 1] / n_splits

        # 当前 fold 的各模型分数
        for k in ['xgb', 'lgb', 'cat', 'rf']:
            s = accuracy_score(y_va, (oof[k][va_idx] > 0.5).astype(int))
            fold_scores[k].append(s)
        # 集成分数
        ens_va = (0.30 * oof['xgb'][va_idx] + 0.25 * oof['lgb'][va_idx]
                  + 0.25 * oof['cat'][va_idx] + 0.20 * oof['rf'][va_idx])
        ens_score = accuracy_score(y_va, (ens_va > 0.5).astype(int))
        fold_scores['ensemble'].append(ens_score)
        print(f"  XGB={fold_scores['xgb'][-1]:.4f}  LGB={fold_scores['lgb'][-1]:.4f}  "
              f"CAT={fold_scores['cat'][-1]:.4f}  RF={fold_scores['rf'][-1]:.4f}  "
              f"ENS={ens_score:.4f}")

    # 全局 OOF 分数
    print("\n" + "=" * 70)
    print("各模型 10 折 OOF 准确率")
    print("=" * 70)
    weights = {'xgb': 0.30, 'lgb': 0.25, 'cat': 0.25, 'rf': 0.20}
    for k in ['xgb', 'lgb', 'cat', 'rf']:
        oof_pred = (oof[k] > 0.5).astype(int)
        acc = accuracy_score(y, oof_pred)
        print(f"  {k.upper():4s}  OOF准确率={acc:.6f}  权重={weights[k]}")

    # 加权集成
    ensemble_oof = sum(weights[k] * oof[k] for k in weights)
    ensemble_test = sum(weights[k] * test_pred[k] for k in weights)

    ens_oof_pred = (ensemble_oof > 0.5).astype(int)
    cv_score = accuracy_score(y, ens_oof_pred)
    print(f"\n[*] 加权集成 OOF 准确率: {cv_score:.6f}")
    print(f"\n分类报告:")
    print(classification_report(y, ens_oof_pred, target_names=['遇难', '生还']))
    print(f"混淆矩阵:\n{confusion_matrix(y, ens_oof_pred)}")

    return ensemble_test, ens_oof_pred, cv_score, oof, test_pred


# ============================================================
# 模块4：可视化
# ============================================================
def plot_feature_importance(X, y, feature_cols):
    """训练一个全量XGBoost获取特征重要性"""
    print("\n" + "=" * 70)
    print("【模块4】特征重要性分析")
    print("=" * 70)
    model = xgb.XGBClassifier(
        n_estimators=500, learning_rate=0.05, max_depth=4,
        random_state=RANDOM_SEED, eval_metric='logloss', verbosity=0
    )
    model.fit(X, y)
    importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=True)
    print(importance.sort_values('importance', ascending=False).to_string(index=False))

    plt.figure(figsize=(10, 8))
    plt.barh(importance['feature'], importance['importance'], color='steelblue')
    plt.xlabel('Feature Importance')
    plt.title('Titanic - XGBoost Feature Importance')
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, 'feature_importance.png')
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"\n特征重要性图已保存: {out_path}")


# ============================================================
# 模块5：生成提交文件 & 保存结果
# ============================================================
def generate_submission(test_ids, predictions, cv_score):
    """生成 Kaggle 提交文件"""
    sub = pd.DataFrame({
        'PassengerId': test_ids,
        'Survived': predictions.astype(int)
    })
    out_path = os.path.join(OUTPUT_DIR, 'submission.csv')
    sub.to_csv(out_path, index=False)
    print(f"\n[OK] 提交文件已生成: {out_path}")
    print(f"   预测生还人数: {sub['Survived'].sum()} / {len(sub)} "
          f"({sub['Survived'].mean():.2%})")
    print(f"   本地 CV 准确率: {cv_score:.6f}")


def save_cv_report(cv_score, oof_dict, y, weights):
    """保存详细的CV结果文档"""
    out_path = os.path.join(OUTPUT_DIR, 'cv_results.txt')
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("Kaggle Titanic - 10折交叉验证结果\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"集成模型 OOF 准确率: {cv_score:.6f}\n\n")
        f.write("各单模型 OOF 准确率:\n")
        for k in ['xgb', 'lgb', 'cat', 'rf']:
            oof_pred = (oof_dict[k] > 0.5).astype(int)
            acc = accuracy_score(y, oof_pred)
            f.write(f"  {k.upper():4s}: {acc:.6f}  (权重 {weights[k]})\n")
        f.write("\n集成混淆矩阵:\n")
        ensemble_oof = sum(weights[k] * oof_dict[k] for k in weights)
        ens_pred = (ensemble_oof > 0.5).astype(int)
        f.write(str(confusion_matrix(y, ens_pred)) + "\n\n")
        f.write("分类报告:\n")
        f.write(classification_report(y, ens_pred, target_names=['遇难', '生还']))
    print(f"[OK] CV报告已保存: {out_path}")


# ============================================================
# 主流程
# ============================================================
def main():
    # 1. 加载数据
    train, test = load_data()
    test_ids = test['PassengerId'].copy()

    # 2. 特征工程
    train, test, feature_cols = feature_engineering(train, test)

    # 3. 准备训练数据
    X = train[feature_cols].astype(float)
    y = train['Survived'].astype(int)
    X_test = test[feature_cols].astype(float)

    # 4. 特征重要性
    plot_feature_importance(X, y, feature_cols)

    # 5. 10折交叉验证 + 集成
    ensemble_test, ens_oof_pred, cv_score, oof, test_pred = \
        cross_validate_ensemble(X, y, X_test, n_splits=10)

    # 6. 生成最终预测
    final_predictions = (ensemble_test > 0.5).astype(int)
    generate_submission(test_ids, final_predictions, cv_score)

    # 7. 保存CV报告
    weights = {'xgb': 0.30, 'lgb': 0.25, 'cat': 0.25, 'rf': 0.20}
    save_cv_report(cv_score, oof, y, weights)

    print("\n" + "=" * 70)
    print("[!] 全部完成！")
    print("=" * 70)
    print(f"[S] 本地 10 折 CV 准确率: {cv_score:.6f}")
    print(f"[F] 提交文件: {os.path.join(OUTPUT_DIR, 'submission.csv')}")
    print(f"[F] 特征重要性图: {os.path.join(OUTPUT_DIR, 'feature_importance.png')}")
    print(f"[F] CV报告: {os.path.join(OUTPUT_DIR, 'cv_results.txt')}")
    print("\n下一步：将 submission.csv 上传到 Kaggle 查看 Public LB 分数")


if __name__ == '__main__':
    main()
