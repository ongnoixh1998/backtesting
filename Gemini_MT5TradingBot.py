import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timedelta, time, date
import time as time_sleep
import logging
import pytz
from abc import ABC, abstractmethod
import numpy as np
from collections import defaultdict
import os

# --- CONFIGURATION ---

SYMBOL = "XAUUSDm"
MAGIC_NUMBER = 234000
LOT_SIZE = 0.01
MAX_OPEN_ORDERS = 1 # <-- Set to 1 to disable DCA as per analysis
DCA_PIPS_TRIGGER = 1000
MAX_STOP_LOSS_PIPS = 40
ATR_MULTIPLIER_SL = 1
ATR_MULTIPLIER_TP = 1
DEFAULT_STOPLOST = 200

# --- NEW: M5 Entry Prediction Filter ---
ENABLE_M5_PREDICTION_FILTER = False # Set to True to enable the M5 prediction check
M5_PREDICTION_PRICE_OFFSET = 1.0   # The price offset to use (e.g., 1.0 for $1)
# --- END NEW ---

# --- STRATEGY SELECTION ---
# This bot is now configured to ONLY use the 'MA_ONLY' strategy.
STRATEGY_TO_USE = 'MA_ONLY' 

# Timezone Configuration (GMT/UTC)
TIMEZONE = pytz.utc

# Timeframes
TIMEFRAMES = {
    'primary': mt5.TIMEFRAME_H4,
    'secondary': mt5.TIMEFRAME_H1,
    'execution': mt5.TIMEFRAME_M15,
    'entry': mt5.TIMEFRAME_M5
}

# --- NEW: Flags to enable/disable specific timeframe checks ---
# Set a check to 'False' to skip its logic in the strategy.
TIMEFRAME_CHECKS_ENABLED = {
    'primary': False,      # H4 check
    'secondary': True,    # H1 check (Set to False to disable)
    'execution': True,    # M15 check (Set to False to disable)
    'entry': True         # M5 check (Set to False to disable)
}

# Indicator Parameters
INDICATOR_PARAMS = {
    'h4_sma_period': 100,
    'h4_adx_period': 14,
    'h4_adx_threshold': 25,
    'h1_sma_period': 100,
    'm15_fast_ema_period': 20,
    'm15_slow_ema_period': 50,
    'm15_atr_period': 14,
    'm5_ema_period': 20
}

# Backtesting Configuration
BACKTEST_MODE = True
BACKTEST_START_DATE = datetime(2025, 10, 1)
BACKTEST_END_DATE = None 
INITIAL_BALANCE = 50.0 # <-- UPDATED
TRADING_FEE_PER_LOT = 16.0 
MONTHLY_LOSS_LIMIT_PERCENT = 30.0 

# --- NEW: Entry Volatility Filter ---
ENTRY_VOLATILITY_FILTER_ENABLED = False
ENTRY_VOLATILITY_TIMEFRAME = TIMEFRAMES['entry'] # Use the M5 entry timeframe
ENTRY_VOLATILITY_PERIOD = 5  # Look at the last 10 candles
ENTRY_VOLATILITY_MAX_AVG_BODY_PIPS = 10 # Max allowed average body size in pips

# --- NO-TRADE DATETIME PERIODS (NEW) ---
# A list of specific datetime ranges (in UTC) to disable new trades.
# Each item is a tuple: (start_datetime, end_datetime).
# IMPORTANT: Use the TIMEZONE.localize() method to make these timezone-aware.
# Set to None or [] to disable this check.
NO_TRADE_PERIODS = [
    # Example: Block trading from Dec 24th, 2025 at 18:00 UTC to Dec 26th, 2025 at 10:00 UTC
    (TIMEZONE.localize(datetime(2025, 12, 24, 18, 0)), TIMEZONE.localize(datetime(2025, 12, 26, 10, 0))),
    
    # Example: Block trading for a specific news hour (e.g., 14:00 to 15:00 UTC on a single day)
    (TIMEZONE.localize(datetime(2026, 3, 15, 14, 0)), TIMEZONE.localize(datetime(2026, 3, 15, 15, 0))),
]
# NO_TRADE_PERIODS = None # Example: Disable checking


# --- GLOBAL LOGGER ---
logger = logging.getLogger(__name__)

# --- UTILITY FUNCTIONS ---

def setup_logger():
    """Sets up the global logger to output to console and dated log files."""
    
    if not os.path.exists('logs'):
        os.makedirs('logs')
        
    if not BACKTEST_MODE:
        debuglog_filename = datetime.now(TIMEZONE).strftime('logs/live/Trading_%Y%m%d.debuglog')
        log_filename = datetime.now(TIMEZONE).strftime('logs/live/Trading_%Y%m%d.log')
    else:
        debuglog_filename = datetime.now(TIMEZONE).strftime('logs/backtest/Trading_%Y%m%d.debuglog')
        log_filename = datetime.now(TIMEZONE).strftime('logs/backtest/Trading_%Y%m%d.log')

    debug_log_dir = os.path.dirname(debuglog_filename)
    info_log_dir = os.path.dirname(log_filename)
    
    os.makedirs(debug_log_dir, exist_ok=True)
    os.makedirs(info_log_dir, exist_ok=True)
    
    logger.setLevel(logging.DEBUG) 

    if not logger.handlers:
        # File handler for detailed DEBUG messages
        file_handler = logging.FileHandler(debuglog_filename)
        file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(file_formatter)
        file_handler.setLevel(logging.DEBUG)
        logger.addHandler(file_handler)

        # Console handler for clean INFO messages
        console_formatter = logging.Formatter('%(message)s') 
        console_stream_handler = logging.StreamHandler()
        console_stream_handler.setFormatter(console_formatter)
        console_stream_handler.setLevel(logging.INFO)
        
        # File handler for INFO-level messages (a cleaner log)
        console_handler = logging.FileHandler(log_filename)
        console_handler.setFormatter(console_formatter)
        console_handler.setLevel(logging.INFO)
        
        logger.addHandler(console_handler)
        logger.addHandler(console_stream_handler)


# --- NEW FUNCTION: Added for CSV logging ---
def write_candle_to_csv(candle_df_row, symbol):
    """
    Appends a single candle (as a 1-row DataFrame) to a CSV file.
    """
    log_dir = 'logs'
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
        
    # Define a filename, e.g., logs/XAUUSDm_M1_candles.csv
    filename = os.path.join(log_dir, f"{symbol}_M1_candles.csv")
    
    # Check if file exists to determine if we need to write the header
    file_exists = os.path.isfile(filename)
    
    try:
        # Append to the CSV
        candle_df_row.to_csv(
            filename, 
            mode='a',                # 'a' for append
            header=not file_exists,  # Write header only if file doesn't exist
            index=False              # Don't write the pandas DataFrame index
        )
    except Exception as e:
        logger.error(f"Failed to write candle to {filename}: {e}")
# --- END NEW FUNCTION ---


def get_rates(symbol, timeframe, count, end_time=None):
    """
    Fetches historical rates from MT5.
    
    In backtest mode, it fetches data *up to* a specific 'end_time'.
    In live mode, it fetches the most recent 'count' bars.
    """
    if BACKTEST_MODE and end_time:
        if end_time.tzinfo is not None:
             end_time = end_time.astimezone(pytz.utc)
        rates = mt5.copy_rates_from(symbol, timeframe, end_time, count)
    else:
        rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, count)

    if rates is None or len(rates) == 0:
        logger.warning(f"Could not fetch {count} rates for {symbol} {timeframe}")
        return None
        
    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s').dt.tz_localize(TIMEZONE)
    return df

def calculate_sma(data, period):
    """Calculates the Simple Moving Average."""
    return data['close'].rolling(window=period).mean()

def calculate_ema(data, period):
    """Calculates the Exponential Moving Average."""
    return data['close'].ewm(span=period, adjust=False).mean()

def calculate_atr(data, period):
    """Calculates the Average True Range."""
    high_low = data['high'] - data['low']
    high_close = (data['high'] - data['close'].shift()).abs()
    low_close = (data['low'] - data['close'].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(window=period).mean()

def calculate_adx(data, period):
    """Calculates ADX, +DI, and -DI using Wilder's smoothing."""
    df = data.copy()
    
    # True Range
    high_low = df['high'] - df['low']
    high_close = (df['high'] - df['close'].shift()).abs()
    low_close = (df['low'] - df['close'].shift()).abs()
    df['tr'] = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    
    # Directional Movement
    df['up_move'] = df['high'].diff()
    df['down_move'] = df['low'].diff() * -1
    
    df['plus_dm'] = 0.0
    mask_plus = (df['up_move'] > df['down_move']) & (df['up_move'] > 0)
    df.loc[mask_plus, 'plus_dm'] = df['up_move']
    
    df['minus_dm'] = 0.0
    mask_minus = (df['down_move'] > df['up_move']) & (df['down_move'] > 0)
    df.loc[mask_minus, 'minus_dm'] = df['down_move']

    # Wilder's Smoothing (RMA)
    atr = df['tr'].ewm(alpha=1/period, adjust=False).mean()
    plus_dm_smoothed = df['plus_dm'].ewm(alpha=1/period, adjust=False).mean()
    minus_dm_smoothed = df['minus_dm'].ewm(alpha=1/period, adjust=False).mean()

    # Directional Indicators
    df['plus_di'] = (plus_dm_smoothed / atr).fillna(0) * 100
    df['minus_di'] = (minus_dm_smoothed / atr).fillna(0) * 100
    
    # Directional Movement Index (DX)
    dx_abs = (df['plus_di'] - df['minus_di']).abs()
    dx_sum = (df['plus_di'] + df['minus_di'])
    df['dx'] = (dx_abs / dx_sum).fillna(0) * 100
    
    # Average Directional Index (ADX)
    df['adx'] = df['dx'].ewm(alpha=1/period, adjust=False).mean()
    
    return df['adx'], df['plus_di'], df['minus_di']

def is_trading_allowed(current_time_aware):
    """
    Checks if trading is allowed at the current time.
    Considers specific no-trade datetime periods.
    
    Args:
        current_time_aware (datetime): A timezone-aware datetime object
                                      (assumed to be in the bot's TIMEZONE).
    Returns:
        bool: True if trading is allowed, False otherwise.
    """
    
    # 1. Check for specific no-trade datetime periods
    if NO_TRADE_PERIODS is not None:
        
        # Iterate over all no-trade periods
        for (start_datetime, end_datetime) in NO_TRADE_PERIODS:
            # Check if the current time is between the start and end datetime
            if start_datetime <= current_time_aware < end_datetime:
                logger.debug(f"[{current_time_aware}] Trading blocked: Current time is within a no-trade period ({start_datetime} to {end_datetime}).")
                return False # Trading is NOT allowed

    # If no checks failed, trading is allowed
    return True


# --- DESIGN PATTERN: STRATEGY INTERFACE ---

class TradingStrategy(ABC):
    """
    Abstract base class (Interface) for all trading strategies.
    Ensures that any strategy we create has a 'get_signal' method.
    """
    @abstractmethod
    def get_signal(self, current_time=None):
        """Returns a signal ('BUY', 'SELL', or None) and a risk/reward ratio."""
        pass

# --- CONCRETE STRATEGY: MULTI-TIMEFRAME MOVING AVERAGE ---

class MultiTimeframeMAStrategy(TradingStrategy):
    """
    Implements a multi-timeframe MA/ADX/EMA crossover strategy.
    
    The logic is:
    1. H4 Trend: Price > H4 SMA(100) AND ADX(14) > 25 AND +DI > -DI (for BUY)
    2. H1 Confirm: Price > H1 SMA(100) (for BUY)
    3. M15 Pullback: M15 EMA(20) is BELOW M15 EMA(50) (price has pulled back)
    4. M5 Entry: M5 Close crosses ABOVE M5 EMA(20) (pullback is ending)
    (Logic is inverted for SELL signals)
    """
    def __init__(self, symbol, timeframes, params, checks_enabled):
        self.symbol = symbol
        self.timeframes = timeframes
        self.params = params
        self.checks_enabled = checks_enabled
        self.point = mt5.symbol_info(self.symbol).point # <-- NEW

    def get_signal(self, current_time=None):
        """Determines the trading signal based on the strategy rules."""
        effective_time = current_time if current_time else datetime.now(TIMEZONE)

        if self._check_buy_conditions(effective_time):
            return "BUY", ATR_MULTIPLIER_TP 
        if self._check_sell_conditions(effective_time):
            return "SELL", ATR_MULTIPLIER_TP 
        return None, ATR_MULTIPLIER_TP

    # --- NEW: Helper function for M5 Price Prediction ---
    def _get_predicted_m5_close(self, current_close, signal_type):
        """
        Applies a price offset to the M5 close price if the prediction filter is enabled.
        """
        if not ENABLE_M5_PREDICTION_FILTER:
            # If filter is disabled, return the original close price
            return current_close
        
        if signal_type == "BUY":
            predicted_price = current_close + M5_PREDICTION_PRICE_OFFSET
            logger.debug(f"M5 BUY Prediction: Using {predicted_price:.2f} (Close {current_close:.2f} + Offset {M5_PREDICTION_PRICE_OFFSET})")
            return predicted_price
        elif signal_type == "SELL":
            predicted_price = current_close - M5_PREDICTION_PRICE_OFFSET
            logger.debug(f"M5 SELL Prediction: Using {predicted_price:.2f} (Close {current_close:.2f} - Offset {M5_PREDICTION_PRICE_OFFSET})")
            return predicted_price
        else:
            # Fallback in case of an unexpected signal_type
            return current_close
    # --- END NEW ---

    def _check_entry_volatility(self, current_time):
        """
        Checks if the average candle body size over a recent period is within limits.
        Returns True if volatility is OK (or filter is disabled), False if it's too high.
        """
        if not ENTRY_VOLATILITY_FILTER_ENABLED:
            return True # Filter is disabled, always pass
        
        # Fetch data (+1 to ensure we have 10 full candles for calculation)
        data_len = ENTRY_VOLATILITY_PERIOD + 1 
        data = get_rates(self.symbol, ENTRY_VOLATILITY_TIMEFRAME, data_len, current_time)
        
        if data is None or len(data) < data_len:
            logger.warning(f"[{current_time}] Volatility Check: Not enough data ({ENTRY_VOLATILITY_TIMEFRAME}).")
            return False # Fail safe, don't trade

        # Calculate absolute body size in pips for all candles
        # We use .iloc[-ENTRY_VOLATILITY_PERIOD:] to get the last 10 *closed* candles
        abs_body_pips = ((data['close'] - data['open']).abs() / self.point).iloc[-ENTRY_VOLATILITY_PERIOD:]
        
        avg_body_pips = abs_body_pips.mean()
        
        logger.debug(f"[{current_time}] Volatility Check: Avg body ({ENTRY_VOLATILITY_TIMEFRAME}, {ENTRY_VOLATILITY_PERIOD}p) = {avg_body_pips:.2f} pips.")

        if avg_body_pips > ENTRY_VOLATILITY_MAX_AVG_BODY_PIPS:
            logger.debug(f"[{current_time}] Volatility Check FAILED: Avg body {avg_body_pips:.2f} > {ENTRY_VOLATILITY_MAX_AVG_BODY_PIPS} pips.")
            return False # Volatility is too high
        
        return True # Volatility is within limits

    def _check_buy_conditions(self, current_time):
        """Checks all conditions for a BUY signal."""
        
        # 1. H4: Main trend check
        if self.checks_enabled['primary']:
            h4_data_len = max(self.params['h4_sma_period'], self.params['h4_adx_period'] * 2) + 5
            h4_data = get_rates(self.symbol, self.timeframes['primary'], h4_data_len, current_time)
            if h4_data is None or len(h4_data) < h4_data_len: 
                logger.debug(f"[{current_time}] MA BUY Check Failed: Not enough H4 data.")
                return False
            
            h4_data['sma'] = calculate_sma(h4_data, self.params['h4_sma_period'])
            h4_sma_val = h4_data['sma'].iloc[-1]
            h4_close_val = h4_data['close'].iloc[-1]
            logger.debug(f"[{current_time}] MA BUY Check: H4 Close={h4_close_val:.2f}, H4 SMA({self.params['h4_sma_period']})={h4_sma_val:.2f}")
            if h4_close_val <= h4_sma_val: return False

            # H4 ADX Trend Strength Check
            h4_data['adx'], h4_data['plus_di'], h4_data['minus_di'] = calculate_adx(h4_data, self.params['h4_adx_period'])
            adx_val = h4_data['adx'].iloc[-1]
            plus_di_val = h4_data['plus_di'].iloc[-1]
            minus_di_val = h4_data['minus_di'].iloc[-1]
            logger.debug(f"[{current_time}] MA BUY Check: H4 ADX({self.params['h4_adx_period']})={adx_val:.2f}, +DI={plus_di_val:.2f}, -DI={minus_di_val:.2f}")
            
            if adx_val <= self.params['h4_adx_threshold']: return False # Trend not strong enough
            if plus_di_val <= minus_di_val: return False # Direction is not UP
        else:
            logger.debug(f"[{current_time}] MA BUY Check: H4 ('primary') check is DISABLED.")

        # 2. H1: Secondary trend check
        if self.checks_enabled['secondary']:
            h1_data = get_rates(self.symbol, self.timeframes['secondary'], self.params['h1_sma_period'] + 5, current_time)
            if h1_data is None or len(h1_data) < self.params['h1_sma_period']: 
                logger.debug(f"[{current_time}] MA BUY Check Failed: Not enough H1 data.")
                return False
            h1_data['sma'] = calculate_sma(h1_data, self.params['h1_sma_period'])
            h1_sma_val = h1_data['sma'].iloc[-1]
            h1_close_val = h1_data['close'].iloc[-1]
            logger.debug(f"[{current_time}] MA BUY Check: H1 Close={h1_close_val:.2f}, H1 SMA({self.params['h1_sma_period']})={h1_sma_val:.2f}")
            if h1_close_val <= h1_sma_val: return False
        else:
            logger.debug(f"[{current_time}] MA BUY Check: H1 ('secondary') check is DISABLED.")

        # 3. M15: Pullback check
        if self.checks_enabled['execution']:
            m15_data = get_rates(self.symbol, self.timeframes['execution'], self.params['m15_slow_ema_period'] + 5, current_time)
            if m15_data is None or len(m15_data) < self.params['m15_slow_ema_period']: 
                logger.debug(f"[{current_time}] MA BUY Check Failed: Not enough M15 data.")
                return False
            m15_data['fast_ema'] = calculate_ema(m15_data, self.params['m15_fast_ema_period'])
            m15_data['slow_ema'] = calculate_ema(m15_data, self.params['m15_slow_ema_period'])
            
            m15_fast_ema_val = m15_data['fast_ema'].iloc[-1]
            m15_slow_ema_val = m15_data['slow_ema'].iloc[-1]
            logger.debug(f"[{current_time}] MA BUY Check: M15 Fast EMA({self.params['m15_fast_ema_period']})={m15_fast_ema_val:.2f}, M15 Slow EMA({self.params['m15_slow_ema_period']})={m15_slow_ema_val:.2f}")

            # --- STRATEGY CHANGE (from Analysis) ---
            # Old logic: Buy on pullback (fast < slow). New logic: Buy on trend confirmation (fast > slow).
            if m15_fast_ema_val <= m15_slow_ema_val: # We now want fast to be *ABOVE* slow (trend confirmation)
                logger.debug(f"[{current_time}] MA BUY Check Failed: M15 trend not confirmed (Fast EMA <= Slow EMA).")
                return False
        else:
            logger.debug(f"[{current_time}] MA BUY Check: M15 ('execution') check is DISABLED.")

        # 4. M5: Entry signal
        if self.checks_enabled['entry']:
            m5_data = get_rates(self.symbol, self.timeframes['entry'], self.params['m5_ema_period'] + 5, current_time)
            if m5_data is None or len(m5_data) < self.params['m5_ema_period']: 
                logger.debug(f"[{current_time}] MA BUY Check Failed: Not enough M5 data.")
                return False
            m5_data['ema'] = calculate_ema(m5_data, self.params['m5_ema_period'])
            m5_ema_val = m5_data['ema'].iloc[-1]
            m5_close_val = m5_data['close'].iloc[-1]
            
            # --- MODIFIED: Use new prediction function ---
            predicted_m5_close = self._get_predicted_m5_close(m5_close_val, "BUY")
            # --- END MODIFIED ---
            
            m5_close_prev = m5_data['close'].iloc[-2]
            m5_ema_prev = m5_data['ema'].iloc[-2]
            logger.debug(f"[{current_time}] MA BUY Check: M5 Close={m5_close_val:.2f}, M5 EMA({self.params['m5_ema_period']})={m5_ema_val:.2f} | Prev Close={m5_close_prev:.2f}, Prev EMA={m5_ema_prev:.2f}")
            
            # Check for a fresh crossover: previous bar was below, current bar is above
            if not (m5_close_prev < m5_ema_prev and predicted_m5_close > m5_ema_val):
                return False
        else:
            logger.debug(f"[{current_time}] MA BUY Check: M5 ('entry') check is DISABLED.")
        
        # Check if *any* check was enabled. If all are disabled, we can't have a signal.
        if not any(self.checks_enabled.values()):
            logger.warning(f"[{current_time}] MA BUY Check Failed: All timeframe checks are disabled. No signal possible.")
            return False

        # 5. Final Entry Volatility Check (NEW)
        if not self._check_entry_volatility(current_time):
            logger.debug(f"[{current_time}] MA BUY Check Failed: Entry volatility is too high.")
            return False

        logger.info(f"[{current_time}] MultiTimeframeMAStrategy: BUY Signal generated.")
        return True

    def _check_sell_conditions(self, current_time):
        """Checks all conditions for a SELL signal."""
        
        # 1. H4: Main trend check
        if self.checks_enabled['primary']:
            h4_data_len = max(self.params['h4_sma_period'], self.params['h4_adx_period'] * 2) + 5
            h4_data = get_rates(self.symbol, self.timeframes['primary'], h4_data_len, current_time)
            if h4_data is None or len(h4_data) < h4_data_len: 
                logger.debug(f"[{current_time}] MA SELL Check Failed: Not enough H4 data.")
                return False
            
            h4_data['sma'] = calculate_sma(h4_data, self.params['h4_sma_period'])
            h4_sma_val = h4_data['sma'].iloc[-1]
            h4_close_val = h4_data['close'].iloc[-1]
            logger.debug(f"[{current_time}] MA SELL Check: H4 Close={h4_close_val:.2f}, H4 SMA({self.params['h4_sma_period']})={h4_sma_val:.2f}")
            if h4_close_val >= h4_sma_val: return False

            # H4 ADX Trend Strength Check
            h4_data['adx'], h4_data['plus_di'], h4_data['minus_di'] = calculate_adx(h4_data, self.params['h4_adx_period'])
            adx_val = h4_data['adx'].iloc[-1]
            plus_di_val = h4_data['plus_di'].iloc[-1]
            minus_di_val = h4_data['minus_di'].iloc[-1]
            logger.debug(f"[{current_time}] MA SELL Check: H4 ADX({self.params['h4_adx_period']})={adx_val:.2f}, +DI={plus_di_val:.2f}, -DI={minus_di_val:.2f}")

            if adx_val <= self.params['h4_adx_threshold']: return False # Trend not strong enough
            if minus_di_val <= plus_di_val: return False # Direction is not DOWN
        else:
            logger.debug(f"[{current_time}] MA SELL Check: H4 ('primary') check is DISABLED.")

        # 2. H1: Secondary trend check
        if self.checks_enabled['secondary']:
            h1_data = get_rates(self.symbol, self.timeframes['secondary'], self.params['h1_sma_period'] + 5, current_time)
            if h1_data is None or len(h1_data) < self.params['h1_sma_period']: 
                logger.debug(f"[{current_time}] MA SELL Check Failed: Not enough H1 data.")
                return False
            h1_data['sma'] = calculate_sma(h1_data, self.params['h1_sma_period'])
            h1_sma_val = h1_data['sma'].iloc[-1]
            h1_close_val = h1_data['close'].iloc[-1]
            logger.debug(f"[{current_time}] MA SELL Check: H1 Close={h1_close_val:.2f}, H1 SMA({self.params['h1_sma_period']})={h1_sma_val:.2f}")
            if h1_close_val >= h1_sma_val: return False
        else:
            logger.debug(f"[{current_time}] MA SELL Check: H1 ('secondary') check is DISABLED.")

        # 3. M15: Pullback (rally) check
        if self.checks_enabled['execution']:
            m15_data = get_rates(self.symbol, self.timeframes['execution'], self.params['m15_slow_ema_period'] + 5, current_time)
            if m15_data is None or len(m15_data) < self.params['m15_slow_ema_period']: 
                logger.debug(f"[{current_time}] MA SELL Check Failed: Not enough M15 data.")
                return False
            m15_data['fast_ema'] = calculate_ema(m15_data, self.params['m15_fast_ema_period'])
            m15_data['slow_ema'] = calculate_ema(m15_data, self.params['m15_slow_ema_period'])
            
            m15_fast_ema_val = m15_data['fast_ema'].iloc[-1]
            m15_slow_ema_val = m15_data['slow_ema'].iloc[-1]
            logger.debug(f"[{current_time}] MA SELL Check: M15 Fast EMA({self.params['m15_fast_ema_period']})={m15_fast_ema_val:.2f}, M15 Slow EMA({self.params['m15_slow_ema_period']})={m15_slow_ema_val:.2f}")
            
            # --- STRATEGY CHANGE (from Analysis) ---
            # Old logic: Sell on pullback (fast > slow). New logic: Sell on trend confirmation (fast < slow).
            if m15_fast_ema_val >= m15_slow_ema_val: # We now want fast to be *BELOW* slow (trend confirmation)
                logger.debug(f"[{current_time}] MA SELL Check Failed: M15 trend not confirmed (Fast EMA >= Slow EMA).")
                return False
        else:
            logger.debug(f"[{current_time}] MA SELL Check: M15 ('execution') check is DISABLED.")

        # 4. M5: Entry signal
        if self.checks_enabled['entry']:
            m5_data = get_rates(self.symbol, self.timeframes['entry'], self.params['m5_ema_period'] + 5, current_time)
            if m5_data is None or len(m5_data) < self.params['m5_ema_period']: 
                logger.debug(f"[{current_time}] MA SELL Check Failed: Not enough M5 data.")
                return False
            m5_data['ema'] = calculate_ema(m5_data, self.params['m5_ema_period'])
            m5_ema_val = m5_data['ema'].iloc[-1]
            m5_close_val = m5_data['close'].iloc[-1]

            # --- MODIFIED: Use new prediction function ---
            predicted_m5_close = self._get_predicted_m5_close(m5_close_val, "SELL")
            # --- END MODIFIED ---

            m5_close_prev = m5_data['close'].iloc[-2]
            m5_ema_prev = m5_data['ema'].iloc[-2]
            logger.debug(f"[{current_time}] MA SELL Check: M5 Close={m5_close_val:.2f}, M5 EMA({self.params['m5_ema_period']})={m5_ema_val:.2f} | Prev Close={m5_close_prev:.2f}, Prev EMA={m5_ema_prev:.2f}")
            
            # Check for a fresh crossover: previous bar was above, current bar is below
            if not (m5_close_prev > m5_ema_prev and predicted_m5_close < m5_ema_val):
                return False
        else:
            logger.debug(f"[{current_time}] MA SELL Check: M5 ('entry') check is DISABLED.")
        
        # Check if *any* check was enabled. If all are disabled, we can't have a signal.
        if not any(self.checks_enabled.values()):
            logger.warning(f"[{current_time}] MA SELL Check Failed: All timeframe checks are disabled. No signal possible.")
            return False

        # 5. Final Entry Volatility Check (NEW)
        if not self._check_entry_volatility(current_time):
            logger.debug(f"[{current_time}] MA SELL Check Failed: Entry volatility is too high.")
            return False

        logger.info(f"[{current_time}] MultiTimeframeMAStrategy: SELL Signal generated.")
        return True

# --- POSITION AND RISK MANAGEMENT (For Live Trading) ---

class PositionManager:
    """
    Handles all trade execution, modification, and closing logic
    for live trading. This is the "hands" of the bot.
    """
    def __init__(self, symbol, magic, lot_size, max_sl_pips, sl_atr_multiplier, tp_atr_multiplier):
        self.symbol = symbol
        self.magic = magic
        self.lot_size = lot_size
        self.max_sl_pips = max_sl_pips
        self.sl_atr_multiplier = sl_atr_multiplier
        self.tp_atr_multiplier = tp_atr_multiplier
        self.initial_tp_distance = 0
        self.initial_sl_distance = 0
        self.point = mt5.symbol_info(self.symbol).point
        
        # Internal state for manual SL/TP management
        self.current_sl = 0.0
        self.current_tp = 0.0

    def get_open_positions(self):
        """Retrieves all open positions managed by this bot's magic number."""
        positions = mt5.positions_get(symbol=self.symbol)
        if positions is None:
            return []
        return [p for p in positions if p.magic == self.magic]

    def execute_trade(self, action_type, risk_reward_ratio):
        """
        Opens a new trade.
        
        - SL is based on 'DEFAULT_STOPLOST' pips.
        - TP is calculated from the SL distance and the 'risk_reward_ratio'.
        - It sends the TP to the server, but sends SL=0.0.
        - The bot then manages the 'self.current_sl' level manually.
        """
        trade_time = datetime.now(TIMEZONE)
        price = mt5.symbol_info_tick(self.symbol).ask if action_type == "BUY" else mt5.symbol_info_tick(self.symbol).bid
        
        # 1. Calculate SL distance
        sl_distance = DEFAULT_STOPLOST * 10 * self.point 
        self.initial_sl_distance = sl_distance # Store for DCA
        
        # 2. Calculate TP distance based on R:R
        tp_distance = sl_distance * risk_reward_ratio
        self.initial_tp_distance = tp_distance # Store for DCA
        
        # 3. Calculate final prices
        tp = price + tp_distance if action_type == "BUY" else price - tp_distance
        sl = price - sl_distance if action_type == "BUY" else price + sl_distance

        # 4. Store levels for manual management
        self.current_sl = sl
        self.current_tp = tp
        logger.info(f"New trade using R:R {risk_reward_ratio}. Manual SL: {self.current_sl:.5f}, Manual TP: {self.current_tp:.5f} (Server SL/TP: 0.0)")

        # 5. Send order
        # --- MODIFIED: Add SL/TP to comment (Broker-friendly format) ---
        comment = f"SL {sl:.2f} TP {tp:.2f}"
        request = self._create_request(action_type, price, 0.0, 0.0, comment) # SL and TP are 0.0
        # --- END MODIFIED ---
        result = mt5.order_send(request)
        
        if result is not None:
            if result.retcode != mt5.TRADE_RETCODE_DONE:
                logger.error(f"Failed to send order: {result.comment} (Retcode: {result.retcode})")
                return None
            else:
                # --- MODIFIED ---
                # Log the actual fill price froam the trade result
                logger.info(f"Successfully opened {action_type} trade for {self.symbol} at {trade_time:%Y-%m-%d %H:%M:%S %Z}. Entry Price: {result.price:.5f}")
                
                # Return the actual fill price, which is more accurate
                return result.price 
                # --- END MODIFIED ---
        else:
            logger.error("Failed to send order: mt5.order_send() returned None. Check MT5 connection.")
            return None

    def manage_dca(self, positions):
        """
        Manages Dollar-Cost Averaging.
        
        If the current price is 'DCA_PIPS_TRIGGER' pips *worse*
        than the *last opened position*, it opens a new order.
        """
            
        if len(positions) >= MAX_OPEN_ORDERS: return

        # 1. Find the last opened position
        try:
            last_position = sorted(positions, key=lambda p: p.time_msc)[-1]
        except Exception as e:
            logger.error(f"DCA check failed: Could not sort positions. Error: {e}")
            return
            
        last_price = last_position.price_open
        is_buy = positions[0].type == mt5.ORDER_TYPE_BUY
        current_price = mt5.symbol_info_tick(self.symbol).bid if is_buy else mt5.symbol_info_tick(self.symbol).ask
        
        # 2. Calculate pips unrealized from the *last* trade
        pips_from_last_trade = (current_price - last_price) / self.point if is_buy else (last_price - current_price) / self.point
        
        logger.debug(f"DCA Check: Last price={last_price:.5f}, Current={current_price:.5f}, Pips from last={pips_from_last_trade:.2f}")

        # 3. Check if trigger is hit
        if pips_from_last_trade < -DCA_PIPS_TRIGGER:
            trade_time = datetime.now(TIMEZONE)
            logger.info(f"DCA Triggered at {trade_time:%Y-%m-%d %H:%M:%S %Z}. (Pips from last: {pips_from_last_trade:.2f})")
            logger.info(f"Opening new {'BUY' if is_buy else 'SELL'} trade.")
            price = mt5.symbol_info_tick(self.symbol).ask if is_buy else mt5.symbol_info_tick(self.symbol).bid
            
            # --- MODIFIED: Calculate new SL/TP to add to comment (Broker-friendly format) ---
            # Pre-calculate the new average price and SL/TP
            current_positions = self.get_open_positions() # Re-fetch to be safe
            if not current_positions:
                 logger.error("DCA triggered but no positions found. Aborting DCA.")
                 return

            total_volume = sum(p.volume for p in current_positions) + self.lot_size
            avg_price = (sum(p.price_open * p.volume for p in current_positions) + (price * self.lot_size)) / total_volume
            
            sl_dist = self.initial_sl_distance
            tp_dist = self.initial_tp_distance
            
            new_sl = avg_price - sl_dist if is_buy else avg_price + sl_dist
            new_tp = avg_price + tp_dist if is_buy else avg_price - tp_dist

            comment = f"SL {new_sl:.2f} TP {new_tp:.2f}"
            logger.info(f"DCA trade comment: {comment}")
            # --- END MODIFIED ---

            request = self._create_request("BUY" if is_buy else "SELL", price, 0.0, 0.0, comment) 
            result = mt5.order_send(request)

            if result is not None:
                if result.retcode == mt5.TRADE_RETCODE_DONE:
                    # After DCA, recalculate avg price and update all positions
                    self._update_positions_sl_tp() 
                else:
                    logger.error(f"Failed to send DCA order: {result.comment} (Retcode: {result.retcode})")
            else:
                logger.error("Failed to send DCA order: mt5.order_send() returned None. Check MT5 connection.")
    
    def _update_positions_sl_tp(self):
        """
        Called after a DCA trade.
        Calculates the new average entry price for all positions.
        Updates the internal 'current_sl' and 'current_tp'.
        Modifies all open positions to use the new server TP (which is 0.0).
        """
        time_sleep.sleep(1) # Give server time to process the new order
        positions = self.get_open_positions()
        if not positions: return

        total_volume = sum(p.volume for p in positions)
        avg_price = sum(p.price_open * p.volume for p in positions) / total_volume
        is_buy = positions[0].type == mt5.ORDER_TYPE_BUY
        
        # Use the stored initial SL and TP distances from the first trade
        sl_dist = self.initial_sl_distance
        tp_dist = self.initial_tp_distance
        
        new_sl = avg_price - sl_dist if is_buy else avg_price + sl_dist
        new_tp = avg_price + tp_dist if is_buy else avg_price - tp_dist

        logger.info(f"DCA update. Updating manual SL/TP levels. New SL: {new_sl:.5f}, New TP: {new_tp:.5f}")
        self.current_sl = new_sl
        self.current_tp = new_tp
        
        # Update all open positions to use the new TP (0.0)
        for pos in positions:
            # We pass self.current_sl but it won't be used, only new_tp (which is 0.0)
            self._update_position_sltp(pos.ticket, self.current_sl, 0.0) # <-- Ensure server TP is 0.0

    def _update_position_sltp(self, ticket, new_sl, new_tp):
        """
        Helper function to update both SL and TP for a single position.
        In this new logic, new_tp will always be 0.0
        """
        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "position": ticket,
            "sl": 0.0, # SL is always 0.0 on server
            "tp": 0.0, 
        }
        result = mt5.order_send(request)
        
        if result is not None:
            if result.retcode != mt5.TRADE_RETCODE_DONE:
                if result.retcode == 10025: # TRADE_RETCODE_NO_CHANGES
                    logger.debug(f"SL/TP for position {ticket} already up-to-date (0.0).")
                else:
                    logger.error(f"Failed to modify SL/TP for {ticket}: {result.comment} (Retcode: {result.retcode})")
            else:
                logger.debug(f"Successfully set server SL/TP to 0.0 for position {ticket}")
        else:
             logger.error(f"Failed to modify SL/TP for {ticket}: mt5.order_send() returned None.")

    def _update_position_sl_only(self, ticket, new_sl):
        """Helper to update only SL (not used in current logic but good to have)."""
        # This function is not currently used, but we make it compliant with the new logic
        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "position": ticket,
            "sl": 0.0,
            "tp": 0.0, 
        }
        result = mt5.order_send(request)
        
        if result is not None:
            if result.retcode != mt5.TRADE_RETCODE_DONE:
                logger.error(f"Failed to modify SL for position {ticket}: {result.comment} (Retcode: {result.retcode})")
            else:
                logger.debug(f"Successfully set manual SL for position {ticket} (by setting 0.0)")
        else:
             logger.error(f"Failed to modify SL for position {ticket}: mt5.order_send() returned None.")

    def _check_positions(self):
        """
        Checks all open positions for manual SL/TP hits.
        This is called on every loop by the main TradingBot.
        """
        positions = self.get_open_positions()
        if not positions:
            return

        try:
            current_bid = mt5.symbol_info_tick(self.symbol).bid
            current_ask = mt5.symbol_info_tick(self.symbol).ask
        except Exception as e:
            logger.error(f"Failed to get current tick in _check_positions: {e}")
            return 

        for pos in positions:
            is_buy = pos.type == mt5.ORDER_TYPE_BUY

            # 1. Check for manual Take Profit
            # This logic is now the ONLY way the bot takes profit.
            if is_buy:
                if self.current_tp != 0.0 and current_bid >= self.current_tp:
                    logger.info(f"Manual TP HIT for BUY {pos.ticket} at {current_bid:.5f}. Closing.")
                    if self._close_position(pos): time_sleep.sleep(0.2); continue
            else: # is_sell
                if self.current_tp != 0.0 and current_ask <= self.current_tp:
                    logger.info(f"Manual TP HIT for SELL {pos.ticket} at {current_ask:.5f}. Closing.")
                    if self._close_position(pos): time_sleep.sleep(0.2); continue

            # 2. Check for manual Stop Loss
            if is_buy:
                if self.current_sl != 0.0 and current_bid <= self.current_sl:
                    logger.info(f"Manual SL HIT for BUY {pos.ticket} at {current_bid:.5f}. Closing.")
                    if self._close_position(pos): time_sleep.sleep(0.2); continue
            else: # is_sell
                if self.current_sl != 0.0 and current_ask >= self.current_sl:
                    logger.info(f"Manual SL HIT for SELL {pos.ticket} at {current_ask:.5f}. Closing.")
                    if self._close_position(pos): time_sleep.sleep(0.2); continue
        
        pass

    def _close_position(self, position):
        """Closes a single position by its position object."""
        is_buy = position.type == mt5.ORDER_TYPE_BUY
        price = mt5.symbol_info_tick(self.symbol).bid if is_buy else mt5.symbol_info_tick(self.symbol).ask
        
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "position": position.ticket,
            "symbol": self.symbol,
            "volume": position.volume,
            "type": mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY,
            "price": price,
            "deviation": 20,
            "magic": self.magic,
            "comment": "Bot Close"
        }
        
        result = mt5.order_send(request)
        
        if result is not None:
            if result.retcode != mt5.TRADE_RETCODE_DONE:
                logger.error(f"Failed to close position {position.ticket}: {result.comment} (Retcode: {result.retcode})")
                return False
            else:
                logger.info(f"Successfully closed position {position.ticket}.")
                return True
        else:
            logger.error(f"Failed to close position {position.ticket}: mt5.order_send() returned None.")
            return False

    def close_all_positions(self):
        """Closes all open positions managed by this bot."""
        positions_to_close = self.get_open_positions()
        if positions_to_close:
            logger.info(f"Closing {len(positions_to_close)} open position(s)...")
            for pos in positions_to_close:
                self._close_position(pos)
                time_sleep.sleep(0.1) 

    def _create_request(self, action_type, price, sl, tp, comment):
        """Helper function to build the MT5 trade request dictionary."""
        return {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.symbol,
            "volume": self.lot_size,
            "type": mt5.ORDER_TYPE_BUY if action_type == "BUY" else mt5.ORDER_TYPE_SELL,
            "price": price,
            "sl": sl, # Will be 0.0
            "tp": tp, # Will be 0.0
            "deviation": 20,
            "magic": self.magic,
            "comment": comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

class MonthlyRiskManager:
    """
    Enforces the monthly equity stop loss rule.
    If equity drops by 'MONTHLY_LOSS_LIMIT_PERCENT' since the
    start of the month, it closes all trades and pauses
    all new trading until the next month.
    """
    def __init__(self, position_manager):
        self.position_manager = position_manager
        self.start_of_month_equity = None
        self.current_month = None
        self.trading_paused = False

    def check_and_update(self):
        """Checks equity and pauses trading if the loss limit is hit."""
        now = datetime.now(TIMEZONE)
        account_info = mt5.account_info()
        if not account_info: return

        # Check for a new month
        if self.current_month != now.month:
            self.current_month = now.month
            self.start_of_month_equity = account_info.equity
            self.trading_paused = False
            logger.info(f"New month. Equity start: ${self.start_of_month_equity:.2f}")

        # Check loss limit
        if self.start_of_month_equity and not self.trading_paused:
            loss_limit = self.start_of_month_equity * (MONTHLY_LOSS_LIMIT_PERCENT / 100.0)
            if self.start_of_month_equity - account_info.equity >= loss_limit:
                logger.critical(f"CRITICAL: MONTHLY {MONTHLY_LOSS_LIMIT_PERCENT}% LOSS LIMIT HIT.")
                logger.critical("Closing all positions and pausing trading until next month.")
                self.trading_paused = True
                self.position_manager.close_all_positions()

# --- THE BOT ORCHESTRATOR FOR LIVE TRADING ---

class TradingBot:
    """
    The main class that orchestrates the live trading components.
    This is the "brain" of the live bot.
    """
    def __init__(self, strategy, position_manager, risk_manager):
        self.strategy = strategy
        self.position_manager = position_manager
        self.risk_manager = risk_manager
        self.daily_stats = {'entries': []}
        self.current_day = datetime.now(TIMEZONE).day
        self.last_check_time = None # Add state to track the last candle time
        logger.info("TradingBot: Initialized for MA_ONLY (polling) strategy.")
        
    def run(self):
        """The main execution loop of the bot."""
        logger.info("Live Trading bot started. Waiting for new M1 candle...")
        try:
            while True:
                # --- New Candle Detection Logic ---
                # We check for a new candle on the M1 timeframe
                m1_data = get_rates(SYMBOL, mt5.TIMEFRAME_M1, 2)
                
                if m1_data is None or len(m1_data) < 2:
                    logger.warning("Could not fetch M1 data for new candle check. Retrying in 1s.")
                    time_sleep.sleep(1)
                    continue
                    
                # Get the timestamp of the *current* (still forming) M1 candle
                new_candle_time = m1_data['time'].iloc[-1]

                # Check if this candle time is different from the one we last processed
                if new_candle_time != self.last_check_time:
                    
                    # --- MODIFICATION START: Write completed candle to CSV ---
                    
                    # The *newly completed* candle is at index -2
                    # We use iloc[[-2]] to get it as a 1-row DataFrame
                    completed_candle_data = m1_data.iloc[[-2]] 
                    
                    logger.info(f"New M1 candle detected: {new_candle_time:%Y-%m-%d %H:%M:%S %Z}. (Writing completed candle: {completed_candle_data['time'].iloc[0]:%Y-%m-%d %H:%M:%S %Z})")
                    self.last_check_time = new_candle_time
                    
                    # Write the *completed* candle to the CSV
                    # (self.strategy.symbol will pass "XAUUSDm" to the function)
                    write_candle_to_csv(completed_candle_data, self.strategy.symbol) 
                    
                    # --- MODIFICATION END ---
                    
                    # --- All trading logic now runs ONCE per new candle ---
                    
                    self._check_for_new_day()
                    self.risk_manager.check_and_update()

                    if not self.risk_manager.trading_paused:
                        
                        open_positions = self.position_manager.get_open_positions()

                        if not open_positions:
                            # --- 1. Polling Logic (if no positions open) ---
                            
                            # Reset SL/TP from any previous trade
                            if self.position_manager.current_sl != 0.0 or self.position_manager.current_tp != 0.0:
                                logger.debug("Resetting manual SL/TP levels.")
                                self.position_manager.current_sl = 0.0
                                self.position_manager.current_tp = 0.0
                            
                            # Poll the strategy for a signal (using the current time)
                            current_check_time = datetime.now(TIMEZONE) # Get time once
                            signal, risk_reward_ratio = self.strategy.get_signal(current_check_time)
                            
                            if signal:
                                if not is_trading_allowed(current_check_time):
                                    logger.info(f"Signal {signal} found, but trading is currently disallowed by date/time rules. Ignoring signal.")
                                else:
                                    logger.info(f"Signal found: {signal}. Executing trade.")
                                    entry_price = self.position_manager.execute_trade(signal, risk_reward_ratio)
                                    if entry_price is not None:
                                        entry_info = (signal, current_check_time, entry_price) # Use consistent time
                                        self.daily_stats['entries'].append(entry_info)
                                    
                        else:
                            # --- 2. Position Management Logic (if positions are open) ---
                            
                            # Check for manual SL/TP at the current tick
                            self.position_manager._check_positions()
                            
                            # Re-fetch positions after checks
                            current_positions_after_check = self.position_manager.get_open_positions()
                            
                            # Manage DCA
                            if current_positions_after_check:
                                self.position_manager.manage_dca(current_positions_after_check)
                    # --- End of per-candle logic ---

                # Sleep to prevent spamming the CPU and MT5 server
                time_sleep.sleep(1) # Check every 1 second for a new M1 candle
        except KeyboardInterrupt:
            logger.info("\nBot stopped by user.")

    def _check_for_new_day(self):
        """Logs a daily summary of P/L and trades when the day changes."""
        now = datetime.now(TIMEZONE)
        if now.day != self.current_day:
            yesterday_start = (now - timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
            yesterday_end = yesterday_start.replace(hour=23, minute=59, second=59, microsecond=0)
            
            deals = mt5.history_deals_get(yesterday_start, yesterday_end)
            
            daily_profit = 0.0
            daily_loss = 0.0
            closed_trades_log = []

            if deals:
                for deal in deals:
                    # Filter by magic and "out" (closing) deals
                    if deal.magic == self.position_manager.magic and deal.entry == mt5.DEAL_ENTRY_OUT:
                        if deal.profit >= 0:
                            daily_profit += deal.profit
                        else:
                            daily_loss += deal.profit
                        deal_time_local = datetime.fromtimestamp(deal.time, tz=pytz.utc).astimezone(TIMEZONE)
                        closed_trades_log.append(
                            f"    - Closed at {deal_time_local:%H:%M:%S %Z} | Price: {deal.price:.2f} | P/L: ${deal.profit:.2f}"
                        )
            
            net_pl = daily_profit + daily_loss
            
            summary_lines = []
            summary_lines.append("\n" + "="*80)
            summary_lines.append(f"DAILY SUMMARY FOR: {yesterday_start:%Y-%m-%d}")
            summary_lines.append(f"  Net P/L: ${net_pl:8.2f} | "
                                 f"Profit: ${daily_profit:8.2f} | "
                                 f"Loss: ${daily_loss:8.2f}")
            summary_lines.append("  --- Entries Today ---")
            buy_count = 0
            sell_count = 0
            for entry_type, entry_time, entry_price in self.daily_stats['entries']:
                summary_lines.append(f"    - {entry_type} at {entry_time:%H:%M:%S %Z} | Price: {entry_price:.2f}")
                if entry_type == 'BUY': buy_count += 1
                else: sell_count += 1
            summary_lines.append(f"  Total Buys: {buy_count} | Total Sells: {sell_count}")
            
            if closed_trades_log:
                summary_lines.append("  --- Closed Trades Today ---")
                summary_lines.extend(closed_trades_log)

            summary_lines.append("="*80 + "\n")
            logger.info("\n".join(summary_lines))
            
            # Reset for the new day
            self.daily_stats = {'entries': []}
            self.current_day = now.day

# --- BACKTESTING ENGINE ---

class BacktestSimulator:
    """
    Manages the state and logic of a backtest.
    It loops over historical M1 data and simulates the
    strategy, position management, and risk rules.
    """
    def __init__(self, strategy, start_date, initial_balance):
        self.strategy = strategy
        self.start_date = TIMEZONE.localize(start_date)
        self.balance = initial_balance
        self.equity = initial_balance
        self.positions = [] # List of position dicts
        self.history = []   # List of closed position dicts
        self.start_of_month_equity = initial_balance
        self.current_month = self.start_date.month
        self.loss_months_count = 0
        self.trading_paused = False
        self.point = mt5.symbol_info(SYMBOL).point
        self.daily_stats = defaultdict(lambda: {'profit': 0, 'loss': 0, 'entries': [], 'closed_trades': []})

    def run(self):
        """Executes the backtest from the start date to the end date."""
        
        # --- Determine End Date and CSV Filename ---
        if BACKTEST_END_DATE:
            end_date = TIMEZONE.localize(BACKTEST_END_DATE) if BACKTEST_END_DATE.tzinfo is None else BACKTEST_END_DATE.astimezone(TIMEZONE)
        else:
            end_date = datetime.now(TIMEZONE)
        
        if not os.path.exists('datasets'):
            os.makedirs('datasets')

        csv_filename = f"datasets/{SYMBOL}_{self.start_date.strftime('%Y%m%d')}_to_{end_date.strftime('%Y%m%d')}_M1_data.csv"
        
        data_iterator = None
        is_df_iterator = False
        start_log_time = self.start_date
        end_log_time = end_date
        data_len = 0
        
        # --- Check if data file already exists ---
        if os.path.exists(csv_filename):
            try:
                logger.info(f"Loading existing data from {csv_filename}")
                df_data = pd.read_csv(csv_filename)
                # Parse time, assuming it was saved as UTC string
                df_data['time'] = pd.to_datetime(df_data['time']).dt.tz_localize(pytz.utc).dt.tz_convert(TIMEZONE)
                
                if df_data.empty:
                    logger.error("Loaded data file is empty. Aborting.")
                    return
                
                # We iterate over DataFrame rows
                data_iterator = df_data.iterrows()
                is_df_iterator = True
                start_log_time = df_data['time'].iloc[0]
                end_log_time = df_data['time'].iloc[-1]
                data_len = len(df_data)

            except Exception as e:
                logger.error(f"Failed to load existing data from {csv_filename}: {e}. Will try fetching new data.")
                data_iterator = None # Force re-fetch
        
        # --- If data not loaded, fetch it ---
        if data_iterator is None:
            logger.info("Fetching new historical data for backtest...")
            data = mt5.copy_rates_range(SYMBOL, mt5.TIMEFRAME_M1, self.start_date, end_date)
            
            if data is None or len(data) == 0:
                logger.error("Could not fetch historical data. Aborting backtest.")
                return

            # Convert to DataFrame for saving
            df_data = pd.DataFrame(data)
            # Localize time to TIMEZONE for CSV
            df_data['time'] = pd.to_datetime(df_data['time'], unit='s').dt.tz_localize(TIMEZONE)
            
            try:
                df_data.to_csv(csv_filename, index=False)
                logger.info(f"Historical data for {SYMBOL} saved to {csv_filename}")
            except Exception as e:
                logger.error(f"Failed to save data to CSV: {e}")
            
            # Use the original numpy structured array for iteration
            data_iterator = enumerate(data)
            is_df_iterator = False
            data_len = len(data)

        logger.info(f"Starting simulation from {start_log_time:%Y-%m-%d %Z} to {end_log_time:%Y-%m-%d %Z} on {data_len} M1 bars.")
        
        current_processing_day = None

        # Loop through every M1 bar
        for i, bar in data_iterator:
            
            current_time = None
            if is_df_iterator:
                # 'bar' is a pd.Series, 'time' is already a datetime object
                current_time = bar['time']
            else:
                # 'bar' is a numpy row, 'time' is an int timestamp
                current_time = datetime.fromtimestamp(bar['time'], tz=TIMEZONE)
            
            if current_processing_day is None:
                current_processing_day = current_time.date()

            # Log daily summary when day changes
            if current_time.date() != current_processing_day:
                self._print_daily_summary(current_processing_day)
                current_processing_day = current_time.date()

            current_price_open = bar['open']
            
            self._check_monthly_risk(current_time)
            
            # --- MODIFIED LINE ---
            # Check if any open positions hit SL or TP on this bar's OPEN price
            self._check_positions(current_price_open, current_time)
            
            if self.trading_paused: continue
            
            # Check for DCA triggers
            self._manage_dca(current_price_open, current_time)

            if not self.positions:
                # Check for a new trade signal
                signal, risk_reward_ratio = self.strategy.get_signal(current_time)
                if signal:
                    if not is_trading_allowed(current_time):
                        logger.debug(f"[{current_time}] Signal {signal} found, but ignored due to no-trade date/period rules.")
                    else:
                        self._execute_trade(signal, current_price_open, current_time, risk_reward_ratio, is_dca=False)
            
        # Close any open positions at the end of the test
        if self.positions:
            last_bar_data = None
            if is_df_iterator:
                # If we used a dataframe, df_data holds the full dataframe
                last_bar_data = df_data.iloc[-1]
            else:
                # If we used the numpy array, 'data' holds it
                last_bar_data = data[-1]
                
            last_price = last_bar_data['close']
            
            if is_df_iterator:
                last_time = last_bar_data['time'] # Already a datetime object
            else:
                last_time = datetime.fromtimestamp(last_bar_data['time'], tz=TIMEZONE)

            logger.info(f"\nClosing {len(self.positions)} open position(s) at end of backtest...")
            for pos in list(self.positions):
                self._close_position(pos, last_price, last_time)

        if current_processing_day:
            self._print_daily_summary(current_processing_day)

        logger.info("\nSimulation complete. Generating final performance report...")
        self.generate_report()

    def _print_daily_summary(self, day):
        """Logs the performance for a single simulated day."""
        stats = self.daily_stats[day]
        net_profit = stats['profit'] + stats['loss']
        buy_count = sum(1 for entry_type, _, _ in stats['entries'] if entry_type == 'BUY')
        sell_count = sum(1 for entry_type, _, _ in stats['entries'] if entry_type == 'SELL')

        summary_lines = []
        summary_lines.append("\n" + "="*80)
        summary_lines.append(f"DAILY SUMMARY FOR: {day:%Y-%m-%d}")
        summary_lines.append(f"  Net P/L: ${net_profit:8.2f} | Profit: ${stats['profit']:8.2f} | Loss: ${stats['loss']:8.2f}")
        summary_lines.append(f"  Total Entries: Buys: {buy_count:2d} | Sells: {sell_count:2d}")
        
        if stats['entries']:
            summary_lines.append("  --- Entries Today ---")
            for entry_type, entry_time, entry_price in stats['entries']:
                summary_lines.append(f"    - {entry_type} at {entry_time:%H:%M:%S %Z} | Price: {entry_price:.2f}")
        
        if stats['closed_trades']:
            summary_lines.append("  --- Closed Trades Today ---")
            for trade in stats['closed_trades']:
                summary_lines.append(
                    f"    - {trade['type']} | "
                    f"Entry: {trade['time_open']:%H:%M:%S %Z} at {trade['price_open']:.2f} | "
                    f"Exit: {trade['time_close']:%H:%M:%S %Z} at {trade['price_close']:.2f} | "
                    f"P/L: ${trade['profit']:.2f}"
                )

        summary_lines.append("="*80)
        logger.info("\n".join(summary_lines))

    def _check_monthly_risk(self, current_time):
        """Simulates the monthly risk manager for the backtest."""
        if current_time.month != self.current_month:
            self.current_month = current_time.month
            self.start_of_month_equity = self.equity
            self.trading_paused = False
            logger.info(f"--- New Month ({current_time.strftime('%Y-%m')}) --- Start Equity: ${self.equity:.2f}")

        loss_limit = self.start_of_month_equity * (MONTHLY_LOSS_LIMIT_PERCENT / 100.0)
        if self.start_of_month_equity - self.equity >= loss_limit and not self.trading_paused:
            logger.critical(f"MONTHLY {MONTHLY_LOSS_LIMIT_PERCENT}% LOSS LIMIT HIT on {current_time.strftime('%Y-%m-%d')}.")
            self.loss_months_count += 1
            self.trading_paused = True
            for pos in list(self.positions):
                self._close_position(pos, pos['price_open'], current_time)

    # --- UPDATED FUNCTION ---
    def _check_positions(self, open_price, current_time):
        """
        Simulates checking for SL/TP hits using ONLY the open price
        of the current bar.
        
        - TP (Take Profit): Closes at the 'open_price' to simulate positive slippage.
        - SL (Stop Order): Closes at the 'open_price' to simulate negative slippage
                          if the market gapped over the stop.
        """
        for pos in list(self.positions):
            # We use list(self.positions) to create a copy,
            # allowing us to safely remove items from the original list inside the loop.
            
            if pos['type'] == "BUY":
                # Check if the open price gapped *above* the TP (Limit Order)
                if open_price >= pos['tp']: 
                    # Fill at the gapped price (open_price), simulating positive slippage
                    self._close_position(pos, open_price, current_time) # <-- CHANGED
                # Check if the open price gapped *below* the SL (Stop Order)
                elif open_price <= pos['sl'] and pos['sl'] != 0.0: 
                    # Fill at the next available price (open_price), simulating slippage
                    self._close_position(pos, open_price, current_time) # <-- CHANGED
                    
            elif pos['type'] == "SELL":
                # Check if the open price gapped *below* the TP (Limit Order)
                if open_price <= pos['tp']: 
                    # Fill at the gapped price (open_price), simulating positive slippage
                    self._close_position(pos, open_price, current_time) # <-- CHANGED
                # Check if the open price gapped *above* the SL (Stop Order)
                elif open_price >= pos['sl'] and pos['sl'] != 0.0: 
                    # Fill at the next available price (open_price), simulating slippage
                    self._close_position(pos, open_price, current_time) # <-- CHANGED
    
    def _manage_dca(self, current_price, current_time):
        """Simulates the DCA logic."""
        if not self.positions or len(self.positions) >= MAX_OPEN_ORDERS:
            return
        
        last_position = sorted(self.positions, key=lambda p: p['time_open'])[-1]
        last_price = last_position['price_open']
        is_buy = self.positions[0]['type'] == 'BUY'
        
        pips_from_last_trade = (current_price - last_price) / self.point if is_buy else (last_price - current_price) / self.point
        
        if pips_from_last_trade < -DCA_PIPS_TRIGGER:
             self._execute_trade(self.positions[0]['type'], current_price, current_time, 1.0, is_dca=True)

    def _execute_trade(self, action_type, price, time, risk_reward_ratio, is_dca=False):
        """Creates a new simulated position in the backtest."""
        trade_date = time.date()
        entry_type_msg = "DCA" if is_dca else "Initial"
        logger.info(f"Executing {entry_type_msg} {action_type} trade at {price:.2f} on {time:%Y-%m-%d %H:%M:%S %Z}")

        if not is_dca: 
            self.daily_stats[trade_date]['entries'].append((action_type, time, price))

        if not is_dca:
            sl_distance = DEFAULT_STOPLOST * 10 * self.point
            tp_distance = sl_distance * risk_reward_ratio
            logger.info(f"Backtest: New trade using R:R {risk_reward_ratio}. SL dist: {sl_distance}, TP dist: {tp_distance}")
        else:
            sl_distance = self.positions[0]['initial_sl_distance']
            tp_distance = self.positions[0]['initial_tp_distance']
        
        tp = price + tp_distance if action_type == "BUY" else price - tp_distance
        sl = price - sl_distance if action_type == "BUY" else price + sl_distance
        
        new_position = {
            'id': len(self.history) + 1, 'type': action_type, 'volume': LOT_SIZE,
            'price_open': price, 'time_open': time, 'sl': sl, 'tp': tp,
            'initial_tp_distance': tp_distance,
            'initial_sl_distance': sl_distance
        }
        self.positions.append(new_position)
        
        if is_dca:
            self._update_avg_sl_tp()

    def _update_avg_sl_tp(self):
        """Simulates updating the SL/TP based on the new average price."""
        if not self.positions: return
        
        total_volume = sum(p['volume'] for p in self.positions)
        avg_price = sum(p['price_open'] * p['volume'] for p in self.positions) / total_volume
        is_buy = self.positions[0]['type'] == 'BUY'
        
        tp_dist = self.positions[0]['initial_tp_distance']
        sl_dist = self.positions[0]['initial_sl_distance']

        new_tp = avg_price + tp_dist if is_buy else avg_price - tp_dist
        new_sl = avg_price - sl_dist if is_buy else avg_price + sl_dist

        for pos in self.positions:
            pos['tp'] = new_tp
            pos['sl'] = new_sl

    def _close_position(self, pos, price_close, time_close):
        """Closes a simulated position and records the P/L."""
        profit = (price_close - pos['price_open']) * (100 * pos['volume']) if pos['type'] == 'BUY' else \
                 (pos['price_open'] - price_close) * (100 * pos['volume'])
        
        fee = pos['volume'] * TRADING_FEE_PER_LOT
        net_profit = profit - fee

        close_date = time_close.date()
        if net_profit > 0:
            self.daily_stats[close_date]['profit'] += net_profit
        else:
            self.daily_stats[close_date]['loss'] += net_profit

        self.balance += net_profit
        self.equity = self.balance 
        pos['price_close'] = price_close
        pos['time_close'] = time_close
        pos['profit'] = net_profit
        
        self.history.append(pos)
        self.daily_stats[close_date]['closed_trades'].append(pos.copy())
        if pos in self.positions:
            self.positions.remove(pos)
        
    def generate_report(self):
        """Prints the final performance summary to the log."""
        report_lines = []
        report_lines.append("\n" + "="*50)
        report_lines.append("--- Backtest Performance Report ---")
        report_lines.append("="*50)

        if not self.history:
            report_lines.append("No trades were executed.")
            logger.info("\n".join(report_lines))
            return

        total_trades = len(self.history)
        wins = [t for t in self.history if t['profit'] > 0]
        win_rate = (len(wins) / total_trades) * 100 if total_trades > 0 else 0
        total_profit = sum(t['profit'] for t in self.history)
        
        gross_profit = sum(t['profit'] for t in wins)
        gross_loss = abs(sum(t['profit']for t in self.history if t['profit'] <= 0))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else 999
        
        durations = [(t['time_close'] - t['time_open']).total_seconds() / 3600 for t in self.history if t.get('time_close')]
        avg_duration_hours = np.mean(durations) if durations else 0
        
        report_lines.append("\n--- Overall Performance ---")
        report_lines.append(f"Final Balance: ${self.balance:.2f}")
        report_lines.append(f"Total Net Profit/Loss: ${total_profit:.2f}")
        report_lines.append(f"Total Number of Trades: {total_trades}")
        report_lines.append(f"Win Rate (%): {win_rate:.2f}%")
        report_lines.append(f"Profit Factor: {profit_factor:.2f}")
        report_lines.append("Maximum Drawdown (%): Not calculated in this version.")
        report_lines.append(f"Average Trade Duration (Hours): {avg_duration_hours:.2f}")
        report_lines.append(f"Number of months 10% loss limit was triggered: {self.loss_months_count}")

        report_lines.append("\n" + "="*80)
        report_lines.append("--- Daily Performance Breakdown ---")
        report_lines.append("="*80)
        sorted_days = sorted(self.daily_stats.keys())
        for day in sorted_days:
            stats = self.daily_stats[day]
            net_profit = stats['profit'] + stats['loss']
            buy_count = sum(1 for entry_type, _, _ in stats['entries'] if entry_type == 'BUY')
            sell_count = sum(1 for entry_type, _, _ in stats['entries'] if entry_type == 'SELL')

            report_lines.append(f"[{day:%Y-%m-%d}] - "
                                f"Net P/L: ${net_profit:8.2f} | "
                                f"Profit: ${stats['profit']:8.2f} | "
                                f"Loss: ${stats['loss']:8.2f} | "
                                f"Buys: {buy_count:2d} | "
                                f"Sells: {sell_count:2d}")
        report_lines.append("="*80)
        logger.info("\n".join(report_lines))


# --- MAIN EXECUTION BLOCK ---

def main():
    """
    Initializes and runs the trading bot.
    
    It acts as a dispatcher:
    - If BACKTEST_MODE is True, it runs the BacktestSimulator.
    - If BACKTEST_MODE is False, it runs the live TradingBot.
    
    It is now hard-coded to only use the MultiTimeframeMAStrategy.
    """
    setup_logger()

    if not mt5.initialize():
        logger.error(f"initialize() failed, error code = {mt5.last_error()}")
        return
        
    logger.info(f"Successfully connected to MetaTrader 5.")

    strategy = None
    
    # --- 1. BACKTESTING MODE ---
    if BACKTEST_MODE:
        logger.info(f"BACKTEST_MODE is ON. Initializing 'MA_ONLY' strategy.")
        strategy = MultiTimeframeMAStrategy(SYMBOL, TIMEFRAMES, INDICATOR_PARAMS, TIMEFRAME_CHECKS_ENABLED) # <-- MODIFIED
        
        # Run the simulator
        if strategy:
            simulator = BacktestSimulator(strategy, BACKTEST_START_DATE, INITIAL_BALANCE)
            simulator.run()
        else:
            logger.critical("No strategy was initialized for backtesting. Exiting.")

    # --- 2. LIVE TRADING MODE ---
    else:
        logger.info(f"LIVE Mode: Initializing 'MA_ONLY' strategy.")
        try:
            strategy = MultiTimeframeMAStrategy(SYMBOL, TIMEFRAMES, INDICATOR_PARAMS, TIMEFRAME_CHECKS_ENABLED) # <-- MODIFIED

        except Exception as e:
            logger.critical(f"Failed to initialize strategy: {e}. Exiting.")
            mt5.shutdown()
            return

        # Run the live bot
        if strategy is None:
             logger.critical("No strategy was initialized. Exiting.")
             mt5.shutdown()
             return
             
        logger.info(f"Starting LIVE trading with {strategy.__class__.__name__}.")
        position_manager = PositionManager(SYMBOL, MAGIC_NUMBER, LOT_SIZE, MAX_STOP_LOSS_PIPS, ATR_MULTIPLIER_SL, ATR_MULTIPLIER_TP)
        risk_manager = MonthlyRiskManager(position_manager)
        bot = TradingBot(strategy, position_manager, risk_manager)
        bot.run()

    # --- 3. SHUTDOWN ---
    mt5.shutdown()
    logger.info("MetaTrader 5 connection closed.")

if __name__ == "__main__":
    main()