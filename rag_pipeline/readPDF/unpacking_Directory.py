
def unpackDirectory(selected_files_path, logger):
    try:
        # Validate input files
        if not selected_files_path:
            raise ValueError("No files provided for processing")

        valid_files = []
        for file_path in selected_files_path:
            if not file_path.exists():
                logger.warning(f"File not found: {file_path}")
                continue
            if not file_path.suffix.lower() == '.pdf':
                logger.warning(f"Not a PDF file: {file_path}")
                continue
            valid_files.append(file_path)

        if not valid_files:
            raise ValueError("No valid PDF files found")

        logger.info(f"📖 Processing Files: {len(valid_files)} PDF file(s)...")

        # print("Valid Files:", valid_files)
        return valid_files

    except Exception as e:
        logger.error(f" Read Pipeline failed: {e}", exc_info=True)
        return {'success': False, 'error': str(e)}