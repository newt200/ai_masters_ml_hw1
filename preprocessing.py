"""Предобработка входного CSV в соответствии с обученной моделью части 4."""
import re
import numpy as np
import pandas as pd

RAW_COLUMNS = ['name', 'year', 'km_driven', 'fuel', 'seller_type',
               'transmission', 'owner', 'mileage', 'engine', 'max_power',
               'torque', 'seats']
DETAILED_BRANDS = {'BMW', 'Volvo', 'Mercedes-Benz', 'Land', 'Audi'}


def derive_name(name):
    if pd.isna(name) or not str(name).strip():
        return np.nan
    words = str(name).split()
    return ' '.join(words[:2]) if words[0] in DETAILED_BRANDS else words[0]


def modify_torque(value):
    if pd.isna(value):
        return np.nan, np.nan
    text = str(value)
    nums = re.findall(r'\d*\.*\,*\d+', text)
    if not nums:
        return np.nan, np.nan
    # Сохраняем правила обученного Pipeline (ячейка 140 ноутбука).
    try:
        first = float(nums[0])
        if 'kgm' in text:
            first *= 9.80665
        second = int(float(nums[-1].replace(',', '')))
        return round(first, 4), second
    except (ValueError, OverflowError):
        return np.nan, np.nan


def prepare_features(raw, expected_columns=None):
    missing = [c for c in RAW_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError('В CSV отсутствуют столбцы: ' + ', '.join(missing))
    X = raw[RAW_COLUMNS].copy()
    for col in ['mileage', 'engine', 'max_power']:
        # В ноутбуке строка ' bhp' кодировалась нулём.
        values = X[col].map(lambda v: '0' if str(v) in ('0', ' bhp')
                            else (str(v).split()[0] if str(v).split() else None))
        X[col] = pd.to_numeric(values, errors='coerce')
    torque = X['torque'].map(modify_torque)
    X[['torque', 'max_torque_rpm']] = pd.DataFrame(torque.tolist(), index=X.index, columns=['torque', 'max_torque_rpm'])
    for col in ['year', 'seats', 'km_driven']:
        X[col] = pd.to_numeric(X[col], errors='coerce')
    if (X['km_driven'] < 0).any():
        raise ValueError('Пробег не может быть отрицательным.')
    X['km_driven_log'] = np.log1p(X['km_driven'])
    X = X.drop(columns='km_driven')
    X['name'] = X['name'].map(derive_name)
    X['first_owner'] = (X['owner'] == 'First Owner').astype(int)
    X['3+_owner'] = X['owner'].isin(['Fourth & Above Owner', 'Third Owner']).astype(int)
    X['test_drive_car'] = (X['owner'] == 'Test Drive Car').astype(int)
    X = X.drop(columns='owner')
    if expected_columns is not None:
        expected = list(expected_columns)
        absent = [c for c in expected if c not in X.columns]
        if absent:
            raise ValueError('Сохранённая модель ожидает другие признаки: ' + ', '.join(absent))
        X = X[expected]
    return X
