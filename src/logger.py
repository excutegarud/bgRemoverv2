import logging
import sys

# Define a standard format for log messages
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_LEVEL = logging.INFO

# 1. Create the base logger
logger = logging.getLogger("bgRemoverApp")
logger.setLevel(LOG_LEVEL)

# 2. Check if handlers are already added to avoid duplicates
if not logger.handlers:
    # 3. Create a console handler (StreamHandler) to output to stdout
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(LOG_LEVEL)

    # 4. Create the formatter and apply it to the handler
    formatter = logging.Formatter(LOG_FORMAT)
    console_handler.setFormatter(formatter)

    # 5. Add the handler to the logger
    logger.addHandler(console_handler)

    # 6. Prevent logs from propagating to the root logger
    logger.propagate = False

logger.info("Central logger initialized.")

