import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Charger les données depuis le CSV et trier par date
df = pd.read_csv('donnees.csv', parse_dates=['Date'])
df = df.sort_values('Date').reset_index(drop=True)

# Nettoyer la colonne "Change %" en retirant le symbole % et convertir en float
df['Change %'] = df['Change %'].str.replace('%', '').astype(float)

# Calculer le RSI (période de 14 jours)
def compute_rsi(data, window=14):
    delta = data['Price'].diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    avg_gain = gain.rolling(window=window, min_periods=1).mean()
    avg_loss = loss.rolling(window=window, min_periods=1).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

df['RSI'] = compute_rsi(df)

# Calculer la condition de breakout sur les 5 jours précédents
df['max_5'] = df['High'].rolling(window=5).max().shift(1)
df['min_5'] = df['Low'].rolling(window=5).min().shift(1)
df['breakout_up'] = df['Price'] > df['max_5']
df['breakout_down'] = df['Price'] < df['min_5']

# Identifier les jours "veille" (le jour précédent un jour multiple de 5)
df['is_veille'] = (df.index + 1) % 5 == 0   # Le jour suivant est un multiple de 5
df['is_veille'] = df['is_veille'].shift(1, fill_value=False)  # Décaler pour identifier la veille
df['is_veille'] = df['is_veille'] & (df.index < len(df) - 1)  # Ignorer la dernière ligne

# Filtrer sur le changement de la veille (entre -0.50% et 1%)
df['prev_change'] = df['Change %'].shift(1)

# Ajouter la condition de "high impact news" pour USD
# (Mettez ici vos dates réelles de news)
news_dates = pd.to_datetime(['2025-03-18'])  # Exemple : 18 mars 2025
df['is_news_day'] = df['Date'].isin(news_dates)
df['next_day_is_news'] = df['is_news_day'].shift(-1, fill_value=False)

# Conditions de RSI
condition_surachete = df['RSI'] > 70
condition_survendu = df['RSI'] < 30

# Condition breakout caché : RSI extrême ET breakout détecté
condition_breakout = (df['breakout_up'] & (df['RSI'] > 70)) | (df['breakout_down'] & (df['RSI'] < 30))

# Signaux valides : 
# - Le jour est une veille (is_veille)
# - Le changement de la veille est entre -0.50% et 1%
# - La veille précède un jour de high impact news (next_day_is_news == True)
# - Et les conditions RSI ou breakout caché sont remplies
valid_signal = (
    df['is_veille'] &
    df['prev_change'].between(-0.50, 1) &
    df['next_day_is_news'] &
    ((condition_surachete | condition_survendu) | condition_breakout)
)
signaux = df[valid_signal].copy()

# Définir le type de signal
signaux['type_signal'] = np.where(
    (signaux['RSI'] > 70) | (signaux['breakout_up'] & (signaux['RSI'] > 70)),
    'Suracheté',
    np.where(
        (signaux['RSI'] < 30) | (signaux['breakout_down'] & (signaux['RSI'] < 30)),
        'Survendu',
        ''
    )
)

# Prix de clôture du jour suivant (signal confirmé le lendemain)
signaux['close_suivant'] = df['Price'].shift(-1).loc[signaux.index]

# Calcul de la performance des signaux :
# Pour un signal "Suracheté" (anticipation d'une baisse) -> performance = Price - close_suivant
# Pour un signal "Survendu" (anticipation d'une hausse) -> performance = close_suivant - Price
signaux['performance'] = np.where(
    signaux['type_signal'] == 'Suracheté',
    signaux['Price'] - signaux['close_suivant'],
    signaux['close_suivant'] - signaux['Price']
)

# Définir le succès du signal
signaux['succes'] = np.where(
    (signaux['type_signal'] == 'Suracheté') & (signaux['close_suivant'] < signaux['Price']) |
    (signaux['type_signal'] == 'Survendu') & (signaux['close_suivant'] > signaux['Price']),
    True, False
)

# Statistiques de performance
taux_succes = signaux['succes'].mean()
rendement_moyen = signaux['performance'].mean()
nombre_signaux = len(signaux)

print(f"Taux de succès : {taux_succes:.2%}")
print(f"Rendement moyen : {rendement_moyen:.4f}")
print(f"Nombre de signaux : {nombre_signaux}")

# Visualisation des signaux sur le graphique des prix
plt.figure(figsize=(12, 6))
plt.plot(df['Date'], df['Price'], label='Prix')
plt.scatter(
    signaux['Date'],
    signaux['Price'],
    color=np.where(signaux['type_signal'] == 'Suracheté', 'red', 'green'),
    marker='o',
    label='Signaux'
)
plt.title('Signaux de trading avec filtre sur le changement de la veille et news')
plt.legend()
plt.show()
