"""
TelcoTemp -- Temperature Monitoring and Visualization System
Supports both CML (microwave links), Meteo (weather stations), and Combined modes
"""

from telcotemp.core.config import AppConfig
from telcotemp.core.log import LoggerManager
from telcotemp.core.initialization import (
    initialize_database,
    initialize_geographical_processing,
)
from telcotemp.processing.calculation_engine import (
    CalculationEngine,
    CombinedCalculationEngine,
)
import argparse
import datetime
import sys


class Application:
    """Unified CLI application for CML, Meteo, and Combined modes."""

    def __init__(self, mode="combined"):
        """
        Initialize application.

        :param mode: "cml", "meteo", or "combined"
        """
        try:
            self.config = AppConfig(mode=mode)
            self.logger_manager = LoggerManager(self.config)
            self.logger = self.logger_manager.get_logger("backend_logger")

            self.logger.info(f"Initializing TelcoTemp in {mode.upper()} mode")

            # Initialize database and metadata provider(s)
            self.engine, self.metadata_provider = initialize_database(
                self.config, self.logger
            )

            # Initialize geographical processing
            self.geo_components = initialize_geographical_processing(self.config)

            # Initialize calculation engine(s)
            if mode == "combined":
                cml_provider, meteo_provider = self.metadata_provider
                self.calculation_engine = CombinedCalculationEngine(
                    self.config,
                    self.logger_manager,
                    cml_provider,
                    meteo_provider,
                    self.geo_components,
                )
            else:
                self.calculation_engine = CalculationEngine(
                    self.config,
                    self.logger_manager,
                    self.metadata_provider,
                    self.geo_components,
                )

            self.logger.info("Application initialized successfully")

        except Exception as e:
            print(f"Error initializing application: {e}")
            import traceback

            traceback.print_exc()
            sys.exit(1)

    @staticmethod
    def parse_arguments():
        """Parse command line arguments."""
        parser = argparse.ArgumentParser(
            description="TelcoTemp - Unified temperature mapping from CML, weather stations, or both",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog="""
Examples:
  # Combined mode (default) - continuous processing
  python run.py
  
  # Combined mode - backfill and continue hourly
  python run.py --first

  # Combined mode - process last week once
  python run.py --first_run
  
  # Combined mode - specific time range
  python run.py --start_time "2024-01-01 00:00" --end_time "2024-01-02 00:00"
  
  # CML mode only
  python run.py --mode cml --start_time "2024-01-01 00:00" --end_time "2024-01-02 00:00"
  
  # Meteo mode only
  python run.py --mode meteo --start_time "2024-01-01 00:00" --end_time "2024-01-02 00:00"
  
  # Combined mode - filter both sources
  python run.py --cml_filter_ids "123,456" --meteo_filter_ids "LKCB,LKKV"
            """,
        )

        parser.add_argument(
            "--mode",
            choices=["cml", "meteo", "combined"],
            default="combined",
            help="Data source mode: cml, meteo, or combined (default: combined)",
        )
        startup = parser.add_mutually_exclusive_group()
        startup.add_argument(
            "--first",
            action="store_true",
            help="Backfill [realtime] startup_window, then continue hourly (default mode: combined)",
        )
        startup.add_argument(
            "--first_run",
            action="store_true",
            help="Process hourly maps for the last week",
        )
        parser.add_argument(
            "--start_time",
            type=str,
            help="Start time in format YYYY-MM-DD HH:MM",
        )
        parser.add_argument(
            "--end_time",
            type=str,
            help="End time in format YYYY-MM-DD HH:MM",
        )
        parser.add_argument(
            "--filter_ids",
            type=str,
            help="Comma-separated list of Link IDs (CML mode) or Station IDs (Meteo mode)",
        )
        parser.add_argument(
            "--cml_filter_ids",
            type=str,
            help="Comma-separated list of Link IDs (Combined mode)",
        )
        parser.add_argument(
            "--meteo_filter_ids",
            type=str,
            help="Comma-separated list of Station IDs (Combined mode)",
        )
        parser.add_argument(
            "--continuous",
            action="store_true",
            help="Run in continuous mode (process every hour)",
        )

        args = parser.parse_args()
        if args.start_time is not None or args.end_time is not None:
            if not (args.start_time and args.end_time):
                parser.error("--start_time and --end_time must be supplied together")
            if args.continuous or args.first_run or args.first:
                parser.error("Choose either an explicit UTC range or a runtime mode")
            try:
                start, end = [datetime.datetime.strptime(t, "%Y-%m-%d %H:%M")
                              for t in (args.start_time, args.end_time)]
            except ValueError:
                parser.error("Use YYYY-MM-DD HH:00 for UTC times")
            if start.minute or end.minute or start >= end:
                parser.error("Use whole UTC hours with start strictly before end")
            args.start_time = start.replace(tzinfo=datetime.timezone.utc)
            args.end_time = end.replace(tzinfo=datetime.timezone.utc)
        return args

    def run(self, args=None):
        """Run the application."""
        try:
            if args is None:
                args = self.parse_arguments()

            # Update mode if specified and different
            if args.mode != self.config.mode:
                self.logger.info(f"Switching to {args.mode.upper()} mode")
                self.__init__(mode=args.mode)

            self.logger.info(f"Starting in {args.mode.upper()} mode")

            def split_ids(value):
                return [item.strip() for item in value.split(",")] if value else None

            if args.mode == "combined":
                filters = {
                    "cml_filter_ids": split_ids(args.cml_filter_ids),
                    "meteo_filter_ids": split_ids(args.meteo_filter_ids),
                }
            else:
                filters = {"filter_ids": split_ids(args.filter_ids)}

            if args.first or args.continuous:
                self.calculation_engine.data_processing_loop(
                    first_run=args.first or args.first_run, **filters
                )
            elif args.first_run:
                # Preserve the legacy seven-day, one-shot historical command.
                end = datetime.datetime.now(datetime.timezone.utc).replace(
                    minute=0, second=0, microsecond=0
                )
                self.calculation_engine.process_time_range(
                    end - datetime.timedelta(days=7), end, **filters
                )
            elif args.start_time and args.end_time:
                self.calculation_engine.process_time_range(args.start_time, args.end_time, **filters)
            elif args.mode == "combined":
                self.calculation_engine.data_processing_loop(**filters)
            else:
                self.logger.error(
                    "Specify --first, --first_run, --continuous, or both --start_time and --end_time"
                )
                sys.exit(1)

            self.logger.info("Processing completed")
        except KeyboardInterrupt:
            self.logger.info("Manual shutdown of the program...")
            sys.exit(0)


def main():
    """Main entry point."""
    args = Application.parse_arguments()
    app = Application(mode=args.mode)
    app.run(args)


if __name__ == "__main__":
    main()
