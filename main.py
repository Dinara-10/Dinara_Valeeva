"""
Основной файл с решением соревнования
Здесь должен быть весь ваш код для создания предсказаний
"""
import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import IsolationForest, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.optimize import minimize



def create_submission(test, p05, p95):
    """
    Пропишите здесь создание файла submission.csv в папку results
    !!! ВНИМАНИЕ !!! ФАЙЛ должен иметь именно такого названия
    """
    import os
    # import pandas as pd
    # Создать пандас таблицу submission
    submission = pd.DataFrame({
        'row_id': test.index,
        'price_p05': p05,
        'price_p95': p95
    })


  
    os.makedirs('results', exist_ok=True)
    submission_path = 'results/submission.csv'
    submission.to_csv(submission_path, index=False)
    
    print(f"Submission файл сохранен: {submission_path}")
    
    return submission_path


def main():
    """
    Главная функция программы
    
    Вы можете изменять эту функцию под свои нужды,
    но обязательно вызовите create_submission() в конце!
    """
    print("=" * 50)
    print("Запуск решения соревнования")
    print("=" * 50)

    GLOBAL_SEED = 322
    CB_MID_SEED = GLOBAL_SEED + 1
    CB_WIDTH_SEED = GLOBAL_SEED + 2
    LGB_SEED = GLOBAL_SEED + 3
    XGB_SEED = GLOBAL_SEED + 4
    HGB_SEED = GLOBAL_SEED + 6
    RF_SEED = GLOBAL_SEED + 7
    QUANTILE_SEED = GLOBAL_SEED + 5

    train = pd.read_csv('data/train.csv')
    test = pd.read_csv('data/test.csv')
    
    train['dt'] = pd.to_datetime(train['dt'])
    test['dt'] = pd.to_datetime(test['dt'])

    train['price_mid'] = (train['price_p05'] + train['price_p95']) / 2
    train['price_width'] = train['price_p95'] - train['price_p05']
    train['log_price_mid'] = np.log1p(train['price_mid'])
    train['log_price_width'] = np.log1p(train['price_width'])

    iso = IsolationForest(n_estimators=200, contamination=0.02, random_state=GLOBAL_SEED)
    iso_feats = train[['price_mid', 'price_width', 'n_stores']].fillna(0)
    train['is_anomaly'] = (iso.fit_predict(iso_feats) == -1).astype(int)
    
    for col in ['price_mid', 'price_width']:
        q1, q99 = train[col].quantile([0.01, 0.99])
        train[col] = train[col].clip(q1, q99)

    prod_stats = train.groupby('product_id').agg({
    'price_mid': ['mean', 'std'],
    'price_width': ['mean', 'std'],
    'activity_flag': 'mean'
    }).fillna(0)
    prod_stats.columns = ['mid_mean', 'mid_std', 'width_mean', 'width_std', 'promo_share']

    def add_features(df, ref, target_enc_dict=None):
        df = df.copy()
        cat_stats = ref.groupby('third_category_id')[['price_mid', 'price_width']].agg(['mean', 'median']).fillna(0)
        cat_stats.columns = ['cat_mid_mean', 'cat_mid_med', 'cat_width_mean', 'cat_width_med']
        df = df.merge(cat_stats, on='third_category_id', how='left')
        
        if 'price_mid' in df.columns:
            for lag in [1,3,7]:
                df[f'price_mid_lag{lag}'] = df.groupby('product_id')['price_mid'].shift(lag)
                df[f'price_width_lag{lag}'] = df.groupby('product_id')['price_width'].shift(lag)
        else:
            last_mid = ref.groupby('product_id')['price_mid'].last()
            last_w1 = ref.groupby('product_id')['price_width'].last()
            last_w3 = ref.groupby('product_id')['price_width'].apply(lambda x: x.iloc[-3] if len(x)>=3 else x.iloc[-1])
            df['price_mid_lag1'] = df['product_id'].map(last_mid).fillna(df['cat_mid_mean'])
            df['price_mid_lag3'] = df['product_id'].map(last_mid).fillna(df['cat_mid_mean'])
            df['price_mid_lag7'] = df['product_id'].map(last_mid).fillna(df['cat_mid_mean'])
            df['price_width_lag1'] = df['product_id'].map(last_w1).fillna(df['cat_width_mean'])
            df['price_width_lag3'] = df['product_id'].map(last_w3).fillna(df['cat_width_mean'])
            df['price_width_lag7'] = df['product_id'].map(last_w3).fillna(df['cat_width_mean'])
    
        df['price_cluster'] = df['product_id'].map(prod_stats['price_cluster']).fillna(-1).astype(int)
        df = df.merge(pca_df, on='product_id', how='left')
        df[['pca_1','pca_2','pca_3']] = df[['pca_1','pca_2','pca_3']].fillna(0)
    
        df['dow_sin'] = np.sin(2*np.pi*df['dow']/7)
        df['dow_cos'] = np.cos(2*np.pi*df['dow']/7)
        df['month_sin'] = np.sin(2*np.pi*df['month']/12)
        df['month_cos'] = np.cos(2*np.pi*df['month']/12)
    
        if target_enc_dict is not None:
            for col, enc in target_enc_dict.items():
                df[f'{col}_te'] = df[col].map(enc).fillna(ref['price_mid'].mean())
        return df
        
    X = StandardScaler().fit_transform(prod_stats)
    prod_stats['price_cluster'] = KMeans(n_clusters=6, random_state=GLOBAL_SEED).fit_predict(X).astype(int)
    
    pca = PCA(n_components=3, random_state=GLOBAL_SEED)
    pca_feats = pca.fit_transform(X)
    pca_df = pd.DataFrame(pca_feats, index=prod_stats.index, columns=['pca_1','pca_2','pca_3']).reset_index()
    
    train['price_cluster'] = train['product_id'].map(prod_stats['price_cluster']).fillna(-1).astype(int)    

    target_enc_dict = {}
    for col in ['third_category_id','second_category_id']:
        target_enc_dict[col] = train.groupby(col)['price_mid'].mean().to_dict()
    
    train_p = add_features(train, train, target_enc_dict).reset_index(drop=True)
    val_start = train['dt'].max() - pd.Timedelta(days=7)
    val = train[train['dt'] >= val_start].copy().reset_index(drop=True)
    val_p = add_features(val, train, target_enc_dict).reset_index(drop=True)
    test_p = add_features(test, train, target_enc_dict)
    
    train_p['is_anomaly'] = train['is_anomaly']
    val_p['is_anomaly'] = 0
    test_p['is_anomaly'] = 0

    features = [
    'n_stores','precpt','avg_temperature','avg_humidity','avg_wind_level',
    'holiday_flag','activity_flag','is_anomaly',
    'management_group_id','first_category_id','second_category_id','third_category_id','price_cluster',
    'dow','day_of_month','week_of_year','month',
    'cat_mid_mean','cat_width_mean',
    'price_mid_lag1','price_mid_lag3','price_mid_lag7',
    'price_width_lag1','price_width_lag3','price_width_lag7',
    'pca_1','pca_2','pca_3',
    'dow_sin','dow_cos','month_sin','month_cos',
    'third_category_id_te','second_category_id_te'
    ]
    
    cat_features = ['management_group_id','first_category_id','second_category_id','third_category_id','price_cluster']
    
    for df in [train_p, val_p, test_p]:
        df[features] = df[features].fillna(0)

        # --- CatBoost ---
    BEST_CB = {
        'learning_rate': 0.06654948611950247,
        'depth': 7,
        'l2_leaf_reg': 10.697538165651816,
        'iterations': 3137
    }
    
    cb_mid = CatBoostRegressor(
        loss_function='RMSE',
        **BEST_CB,
        random_strength=1.0,
        random_seed=CB_MID_SEED,
        verbose=100
    )
    cb_width = CatBoostRegressor(
        loss_function='RMSE',
        **{**BEST_CB, 'l2_leaf_reg': BEST_CB['l2_leaf_reg'] + 1.0},
        random_strength=1.0,
        random_seed=CB_WIDTH_SEED,
        verbose=100
    )
    cb_mid.fit(train_p[features], np.log1p(train['price_mid']), cat_features)
    cb_width.fit(train_p[features], np.log1p(train['price_width']), cat_features)
    
    # --- LightGBM ---
    BEST_LGB = {
        'objective': 'regression',
        'metric': 'rmse',
        'num_leaves': 60,
        'learning_rate': 0.04406194867393558,
        'feature_fraction': 0.647518319396281,
        'bagging_fraction': 0.8882892133039927,
        'bagging_freq': 10,
        'min_data_in_leaf': 35,
        'verbose': -1,
        'random_state': LGB_SEED
    }
    lgb_train_mid = lgb.Dataset(train_p[features], np.log1p(train['price_mid']))
    lgb_train_width = lgb.Dataset(train_p[features], np.log1p(train['price_width']))
    lgb_mid = lgb.train(BEST_LGB, lgb_train_mid, num_boost_round=1500)
    lgb_width = lgb.train(BEST_LGB, lgb_train_width, num_boost_round=1500)
    
    # --- XGBoost ---
    BEST_XGB = {
        'objective': 'reg:squarederror',
        'eval_metric': 'rmse',
        'max_depth': 4,
        'learning_rate': 0.03972601830634432,
        'subsample': 0.6748817354596062,
        'colsample_bytree': 0.8051345287706828,
        'alpha': 0.08148236443580537,
        'lambda': 4.649847991284438,
        'seed': XGB_SEED,
        'verbosity': 1
    }
    xgb_train_mid = xgb.DMatrix(train_p[features], np.log1p(train['price_mid']))
    xgb_train_width = xgb.DMatrix(train_p[features], np.log1p(train['price_width']))
    xgb_mid = xgb.train(BEST_XGB, xgb_train_mid, num_boost_round=1500, verbose_eval=100)
    xgb_width = xgb.train(BEST_XGB, xgb_train_width, num_boost_round=1500, verbose_eval=100)
    
    # --- HistGradientBoosting ---
    BEST_HGB = {
        'loss': 'squared_error',
        'learning_rate': 0.08394788565423823,
        'max_iter': 1706,
        'max_depth': 6,
        'random_state': HGB_SEED
    }
    hgb_mid = HistGradientBoostingRegressor(**BEST_HGB)
    hgb_width = HistGradientBoostingRegressor(**BEST_HGB)
    hgb_mid.fit(train_p[features], train['price_mid'])
    hgb_width.fit(train_p[features], train['price_width'])
    
    # --- RandomForest ---
    BEST_RF = {
        'n_estimators': 1000,
        'max_depth': 20,
        'min_samples_split': 12,
        'random_state': RF_SEED,
        'n_jobs': -1
    }
    rf_mid = RandomForestRegressor(**BEST_RF)
    rf_width = RandomForestRegressor(**BEST_RF)
    rf_mid.fit(train_p[features], train['price_mid'])
    rf_width.fit(train_p[features], train['price_width'])

    model_p05 = CatBoostRegressor(loss_function='Quantile:alpha=0.05', iterations=1200, learning_rate=0.03, depth=6, random_seed=QUANTILE_SEED, verbose=0)
    model_p95 = CatBoostRegressor(loss_function='Quantile:alpha=0.95', iterations=1200, learning_rate=0.03, depth=6, random_seed=QUANTILE_SEED+1, verbose=0)
    model_p05.fit(train_p[features], train['price_p05'], cat_features)
    model_p95.fit(train_p[features], train['price_p95'], cat_features)

    model_p05 = CatBoostRegressor(loss_function='Quantile:alpha=0.05', iterations=1200, learning_rate=0.03, depth=6, random_seed=QUANTILE_SEED, verbose=0)
    model_p95 = CatBoostRegressor(loss_function='Quantile:alpha=0.95', iterations=1200, learning_rate=0.03, depth=6, random_seed=QUANTILE_SEED+1, verbose=0)
    model_p05.fit(train_p[features], train['price_p05'], cat_features)
    model_p95.fit(train_p[features], train['price_p95'], cat_features)
    
    def iou(y1, y2, p1, p2):
        inter = np.maximum(0, np.minimum(y2, p2) - np.maximum(y1, p1))
        union = np.maximum(y2, p2) - np.minimum(y1, p1)
        return np.mean(inter / (union + 1e-8))

    # Прогнозы для кластерных факторов
    mid_val_cb = np.expm1(cb_mid.predict(val_p[features]))
    width_val_cb = np.expm1(cb_width.predict(val_p[features]))
    mid_val_lgb = np.expm1(lgb_mid.predict(val_p[features]))
    width_val_lgb = np.expm1(lgb_width.predict(val_p[features]))
    xgb_val = xgb.DMatrix(val_p[features])
    mid_val_xgb = np.expm1(xgb_mid.predict(xgb_val))
    width_val_xgb = np.expm1(xgb_width.predict(xgb_val))
    mid_val_hgb = hgb_mid.predict(val_p[features])  # ← НОВОЕ
    width_val_hgb = hgb_width.predict(val_p[features])  # ← НОВОЕ
    mid_val_rf = rf_mid.predict(val_p[features])  # ← НОВОЕ
    width_val_rf = rf_width.predict(val_p[features])  # ← НОВОЕ
    
    # Усреднение 5 моделей
    mid_val = (mid_val_cb + mid_val_lgb + mid_val_xgb + mid_val_hgb + mid_val_rf) / 5
    width_val = (width_val_cb + width_val_lgb + width_val_xgb + width_val_hgb + width_val_rf) / 5
    
    factors = {}
    for c in val_p['price_cluster'].unique():
        mask = val_p['price_cluster'] == c
        if mask.sum() < 50:
            factors[c] = 1.1
            continue
        best, bf = -1, 1.0
        for f in np.arange(0.95, 1.2, 0.01):
            p05 = mid_val[mask] - width_val[mask]*f/2
            p95 = mid_val[mask] + width_val[mask]*f/2
            score = iou(val.loc[mask,'price_p05'].values, val.loc[mask,'price_p95'].values, p05, p95)
            if score > best:
                best, bf = score, f
        factors[c] = bf


    cb_mid_v = np.expm1(cb_mid.predict(val_p[features]))
    lgb_mid_v = np.expm1(lgb_mid.predict(val_p[features]))
    xgb_mid_v = np.expm1(xgb_mid.predict(xgb_val))
    hgb_mid_v = hgb_mid.predict(val_p[features])  
    rf_mid_v = rf_mid.predict(val_p[features]) 
    
    cb_width_v = np.expm1(cb_width.predict(val_p[features]))
    lgb_width_v = np.expm1(lgb_width.predict(val_p[features]))
    xgb_width_v = np.expm1(xgb_width.predict(xgb_val))
    hgb_width_v = hgb_width.predict(val_p[features]) 
    rf_width_v = rf_width.predict(val_p[features])  
    
    p05_q_v = model_p05.predict(val_p[features])
    p95_q_v = model_p95.predict(val_p[features])

    def calc_iou_single(mid_pred, width_pred):
        factor_v = val_p['price_cluster'].map(factors).fillna(1.1)
        p05_mw = mid_pred - width_pred * factor_v / 2
        p95_mw = mid_pred + width_pred * factor_v / 2
        p05 = 0.6 * p05_q_v + 0.4 * p05_mw
        p95 = 0.6 * p95_q_v + 0.4 * p95_mw
        promo_v = val_p['activity_flag'] == 1
        p05[promo_v] *= 0.992
        p95[promo_v] *= 0.995
        holiday_v = val_p['holiday_flag'] == 1
        p05[holiday_v] *= 1.001
        p95[holiday_v] *= 1.004
        p05 = np.minimum(p05, p95)
        return iou(val['price_p05'].values, val['price_p95'].values, p05, p95)

    print("IoU по отдельным моделям:")
    print(f"  CatBoost: {calc_iou_single(cb_mid_v, cb_width_v):.6f}")
    print(f"  LightGBM: {calc_iou_single(lgb_mid_v, lgb_width_v):.6f}")
    print(f"  XGBoost:  {calc_iou_single(xgb_mid_v, xgb_width_v):.6f}")
    print(f"  HistGB:   {calc_iou_single(hgb_mid_v, hgb_width_v):.6f}")
    print(f"  RandomForest: {calc_iou_single(rf_mid_v, rf_width_v):.6f}")

    def ensemble_iou(weights):
        w_cb, w_lgb, w_xgb, w_hgb, w_rf = weights
        # Нормализация весов
        total = sum(weights)
        if total == 0:
            return 10.0
        w_cb, w_lgb, w_xgb, w_hgb, w_rf = [w/total for w in weights]
        
        # Ансамбль
        mid_v = (w_cb * cb_mid_v + w_lgb * lgb_mid_v + w_xgb * xgb_mid_v +
                 w_hgb * hgb_mid_v + w_rf * rf_mid_v)
        width_v = (w_cb * cb_width_v + w_lgb * lgb_width_v + w_xgb * xgb_width_v +
                   w_hgb * hgb_width_v + w_rf * rf_width_v)
        
        factor_v = val_p['price_cluster'].map(factors).fillna(1.1)
        p05_mw_v = mid_v - width_v * factor_v / 2
        p95_mw_v = mid_v + width_v * factor_v / 2
        
        p05_v = 0.6 * p05_q_v + 0.4 * p05_mw_v
        p95_v = 0.6 * p95_q_v + 0.4 * p95_mw_v
        
        promo_v = val_p['activity_flag'] == 1
        p05_v[promo_v] *= 0.992
        p95_v[promo_v] *= 0.995
        holiday_v = val_p['holiday_flag'] == 1
        p05_v[holiday_v] *= 1.001
        p95_v[holiday_v] *= 1.004
        p05_v = np.minimum(p05_v, p95_v)
        
        iou_score = iou(val['price_p05'].values, val['price_p95'].values, p05_v, p95_v)
        return -iou_score  # минимизируем
    

    # Оптимизация с 5 весами
    result = minimize(
        ensemble_iou,
        x0=[0.2, 0.2, 0.2, 0.2, 0.2],
        bounds=[(0.05, 0.5)]*5,  
        method='L-BFGS-B'
    )
    
    w_cb, w_lgb, w_xgb, w_hgb, w_rf = result.x
    total = sum([w_cb, w_lgb, w_xgb, w_hgb, w_rf])
    best_w_cb = w_cb / total
    best_w_lgb = w_lgb / total
    best_w_xgb = w_xgb / total
    best_w_hgb = w_hgb / total
    best_w_rf = w_rf / total
    
    print(f"Оптимальные веса:")
    print(f"  CB={best_w_cb:.4f}, LGB={best_w_lgb:.4f}, XGB={best_w_xgb:.4f}")
    print(f"  HGB={best_w_hgb:.4f}, RF={best_w_rf:.4f}")

    # Пересчитываем прогноз с оптимальными весами
    mid_v_opt = (best_w_cb * cb_mid_v + best_w_lgb * lgb_mid_v + best_w_xgb * xgb_mid_v +
                 best_w_hgb * hgb_mid_v + best_w_rf * rf_mid_v)
    width_v_opt = (best_w_cb * cb_width_v + best_w_lgb * lgb_width_v + best_w_xgb * xgb_width_v +
                   best_w_hgb * hgb_width_v + best_w_rf * rf_width_v)
    
    factor_v_opt = val_p['price_cluster'].map(factors).fillna(1.1)
    p05_v_opt = mid_v_opt - width_v_opt * factor_v_opt / 2
    p95_v_opt = mid_v_opt + width_v_opt * factor_v_opt / 2
    
    p05_v_opt = 0.6 * p05_q_v + 0.4 * p05_v_opt
    p95_v_opt = 0.6 * p95_q_v + 0.4 * p95_v_opt
    
    promo_v = val_p['activity_flag'] == 1
    p05_v_opt[promo_v] *= 0.992
    p95_v_opt[promo_v] *= 0.995
    holiday_v = val_p['holiday_flag'] == 1
    p05_v_opt[holiday_v] *= 1.001
    p95_v_opt[holiday_v] *= 1.004
    p05_v_opt = np.minimum(p05_v_opt, p95_v_opt)
    
    narrow_factors = {}
    for c in val_p['price_cluster'].unique():
        mask = val_p['price_cluster'] == c
        if mask.sum() == 0:
            narrow_factors[c] = 0.92
            continue
        best_factor = 0.92
        best_score = -1
        for f in [0.88, 0.90, 0.92, 0.94, 0.96]:
            p05_tmp = p05_v_opt[mask].copy()
            p95_tmp = p95_v_opt[mask].copy()
            current_w = p95_tmp - p05_tmp
            new_w = current_w * f
            median = (p05_tmp + p95_tmp) / 2
            p05_s = median - new_w / 2
            p95_s = median + new_w / 2
            true_p05 = val.loc[mask, 'price_p05'].values
            true_p95 = val.loc[mask, 'price_p95'].values
            score = iou(true_p05, true_p95, p05_s, p95_s)
            if score > best_score:
                best_score, best_factor = score, f
        narrow_factors[c] = best_factor
        
    cb_mid_t = np.expm1(cb_mid.predict(test_p[features]))
    cb_width_t = np.expm1(cb_width.predict(test_p[features]))
    lgb_mid_t = np.expm1(lgb_mid.predict(test_p[features]))
    lgb_width_t = np.expm1(lgb_width.predict(test_p[features]))
    xgb_test = xgb.DMatrix(test_p[features])
    xgb_mid_t = np.expm1(xgb_mid.predict(xgb_test))
    xgb_width_t = np.expm1(xgb_width.predict(xgb_test))
    hgb_mid_t = hgb_mid.predict(test_p[features]) 
    hgb_width_t = hgb_width.predict(test_p[features])  
    rf_mid_t = rf_mid.predict(test_p[features])  
    rf_width_t = rf_width.predict(test_p[features]) 
    
  
    mid_t = (best_w_cb * cb_mid_t + best_w_lgb * lgb_mid_t + best_w_xgb * xgb_mid_t +
             best_w_hgb * hgb_mid_t + best_w_rf * rf_mid_t)
    width_t = (best_w_cb * cb_width_t + best_w_lgb * lgb_width_t + best_w_xgb * xgb_width_t +
               best_w_hgb * hgb_width_t + best_w_rf * rf_width_t)
    
    factor = test_p['price_cluster'].map(factors).fillna(1.1)
    p05_mw = mid_t - width_t * factor / 2
    p95_mw = mid_t + width_t * factor / 2
    
    p05_q = model_p05.predict(test_p[features])
    p95_q = model_p95.predict(test_p[features])
    
    p05 = 0.6 * p05_q + 0.4 * p05_mw
    p95 = 0.6 * p95_q + 0.4 * p95_mw
    
    narrow_factor = test_p['price_cluster'].map(narrow_factors).fillna(0.92)
    current_width = p95 - p05
    narrowed_width = current_width * narrow_factor
    median_price = (p05 + p95) / 2
    p05 = median_price - narrowed_width / 2
    p95 = median_price + narrowed_width / 2
    
    promo = test_p['activity_flag'] == 1
    p05[promo] *= 0.992
    p95[promo] *= 0.995
    holiday = test_p['holiday_flag'] == 1
    p05[holiday] *= 1.001
    p95[holiday] *= 1.004
    p05 = np.minimum(p05, p95)

    
    # Создание submission файла (ОБЯЗАТЕЛЬНО!)
    # create_submission(predictions)
    create_submission(test, p05, p95)
    
    print("=" * 50)
    print("Выполнение завершено успешно!")
    print("=" * 50)


if __name__ == "__main__":
    main()
