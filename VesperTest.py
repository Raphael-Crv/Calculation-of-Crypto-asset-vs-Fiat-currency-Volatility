
"""
Crypto-to-Fiat Volatility Calculator
Calculates daily volatility of cryptocurrencies against fiat currencies using Binance data.
Uses standard price volatility formula: √(Σ(Pav - Pi)² / n)
"""

import ccxt
import pandas as pd
import numpy as np
import csv
import logging
from typing import List, Dict, Optional, Tuple
import sys

# CONFIGURATION 
FIAT_CURRENCY = "EUR"  # Target fiat currency (EUR, USD, GBP, etc.)
HISTORICAL_DAYS = 30   # Number of days for volatility calculation
OUTPUT_FILE = "crypto_volatility.csv"  # Output CSV filename

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

class CryptoVolatilityCalculator:
    def __init__(self, fiat_currency: str = FIAT_CURRENCY, 
                 historical_days: int = HISTORICAL_DAYS):
        """
        Initialize the volatility calculator.
        
        Args:
            fiat_currency: Target fiat currency (e.g., 'EUR', 'USD')
            historical_days: Number of days for volatility calculation
        """
        self.fiat_currency = fiat_currency.upper()
        self.historical_days = historical_days
        self.exchange = None
        self.results = []
        
        # Initialize Binance exchange
        self._initialize_exchange()
    
    def _initialize_exchange(self) -> None:
        """Initialize Binance exchange connection."""
        try:
            self.exchange = ccxt.binance({
                'rateLimit': 1000,
                'enableRateLimit': True,
            })
        except Exception as e:
            logger.error(f"Failed to initialize Binance exchange: {e}")
            sys.exit(1)
    
    def get_fiat_pairs(self) -> List[str]:
        """Get all crypto/fiat trading pairs for the specified fiat currency."""
        try:
            print(f"Fetching {self.fiat_currency} trading pairs...")
            markets = self.exchange.load_markets()
            
            fiat_pairs = [
                symbol for symbol, market in markets.items() 
                if market['quote'] == self.fiat_currency and market['active']
            ]
            
            print(f"Found {len(fiat_pairs)} pairs")
            return sorted(fiat_pairs)
            
        except Exception as e:
            logger.error(f"Error fetching trading pairs: {e}")
            return []
    
    def fetch_ohlcv_data(self, symbol: str) -> Optional[pd.DataFrame]:
        """Fetch OHLCV data for a trading pair."""
        try:
            # Calculate timestamp for historical data
            since = self.exchange.milliseconds() - (self.historical_days + 3) * 24 * 60 * 60 * 1000
            
            ohlcv = self.exchange.fetch_ohlcv(
                symbol=symbol,
                timeframe='1d',
                since=since,
                limit=self.historical_days + 3
            )
            
            if len(ohlcv) < self.historical_days:
                return None
            
            df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df = df.sort_values('timestamp').reset_index(drop=True)
            df = df.tail(self.historical_days)
            
            return df
            
        except Exception as e:
            return None
    
    def calculate_volatility(self, df: pd.DataFrame) -> Tuple[float, float, float]:
        """
        Calculate daily volatility using standard price volatility formula.
        
        Formula: 
        1. Calculate mean price (Pav)
        2. Calculate squared deviations: (Pav - Pi)²
        3. Calculate variance: Σ(Pav - Pi)² / n
        4. Calculate volatility: √(variance)
        
        Args:
            df: DataFrame with OHLCV data
            
        Returns:
            Tuple of (daily_volatility, last_price, average_volume)
        """
        # Step 1: Get daily closing prices
        prices = df['close'].values
        n = len(prices)
        
        # Step 2: Calculate mean price (Pav)
        mean_price = np.mean(prices)
        
        # Step 3: Calculate squared deviations (Pav - Pi)²
        squared_deviations = (mean_price - prices) ** 2
        
        # Step 4: Calculate variance = Σ(Pav - Pi)² / n
        variance = np.sum(squared_deviations) / n
        
        # Step 5: Calculate daily volatility = √(variance)
        daily_volatility = np.sqrt(variance)
        
        # Get last price and average volume
        last_price = df['close'].iloc[-1]
        average_volume = df['volume'].mean()
        
        return daily_volatility, last_price, average_volume
    
    def process_pair(self, symbol: str) -> Optional[Dict]:
        """Process a single trading pair and calculate its volatility."""
        try:
            df = self.fetch_ohlcv_data(symbol)
            if df is None:
                return None
            
            volatility, last_price, avg_volume = self.calculate_volatility(df)
            base_currency = symbol.split('/')[0]
            
            result = {
                'base': base_currency,
                'quote': self.fiat_currency,
                'daily_volatility': round(volatility, 4),
                'last_price': round(last_price, 2),
                'average_volume': round(avg_volume, 2)
            }
            
            return result
            
        except Exception as e:
            return None
    
    def save_to_csv(self, filename: str = OUTPUT_FILE) -> None:
        """Save results to CSV file."""
        try:
            with open(filename, 'w', newline='', encoding='utf-8') as csvfile:
                fieldnames = ['base', 'quote', 'daily_volatility', 'last_price', 'average_volume']
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                for result in self.results:
                    writer.writerow(result)
            
            print(f"CSV file created: {filename}")
            
        except Exception as e:
            logger.error(f"Error saving to CSV: {e}")
    
    def print_summary(self) -> None:
        """Print basic summary."""
        if not self.results:
            return
        
        volatilities = [r['daily_volatility'] for r in self.results]
        print(f"Summary: {len(self.results)} pairs, avg volatility: {np.mean(volatilities):.4f}")
    
    def run(self) -> None:
        """Run the complete volatility calculation process."""
        print(f"Calculating volatility for {self.fiat_currency} pairs ({self.historical_days} days)...")
        
        pairs = self.get_fiat_pairs()
        if not pairs:
            print("No trading pairs found")
            return
        
        print(f"Processing {len(pairs)} pairs...")
        processed_count = 0
        
        for i, symbol in enumerate(pairs, 1):
            print(f"\rProgress: {i}/{len(pairs)}", end='', flush=True)
            result = self.process_pair(symbol)
            if result:
                self.results.append(result)
                processed_count += 1
        
        print(f"\nCompleted: {processed_count}/{len(pairs)} pairs processed")
        
        if self.results:
            self.save_to_csv()
            self.print_summary()
        else:
            print("No results to save")


def main():
    """Main function to run the volatility calculator."""
    try:
        calculator = CryptoVolatilityCalculator(
            fiat_currency=FIAT_CURRENCY,
            historical_days=HISTORICAL_DAYS
        )
        calculator.run()
        
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()