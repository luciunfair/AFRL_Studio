import os
import random
import csv
import time
import FreeSimpleGUI as psg


def format_time(seconds):
    """Formats seconds into an HH:MM:SS string."""
    if seconds is None or seconds < 0:
        return "Calculating..."

    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)

    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _extract_per_file(window, folder_path, fragment_size, num_fragments, dest_csv, pad_small_files: bool) -> bool:
    """Extracts up to `num_fragments` random L-byte chunks from each regular file in `folder_path`.

    When `pad_small_files` is True, files strictly smaller than `fragment_size` are padded to
    `fragment_size` with uniform random bytes. Trailing remainder bytes of files >= `fragment_size`
    are never padded so multi-block unencrypted files are never contaminated with random bytes.
    """
    dest_abs = os.path.normcase(os.path.abspath(dest_csv))
    try:
        entries = os.listdir(folder_path)
    except OSError as e:
        psg.popup_error(f"Cannot list source folder '{folder_path}': {e}")
        return False

    regular_files = [
        fn for fn in entries
        if os.path.isfile(os.path.join(folder_path, fn))
        and os.path.normcase(os.path.abspath(os.path.join(folder_path, fn))) != dest_abs
    ]
    total_files = len(regular_files)
    if total_files == 0:
        psg.popup_error("No regular files found in the selected source folder.")
        return False

    skipped_files = 0
    processed_files = 0
    fragments_written = 0

    window['-STATUS-'].update(f'Scanning {total_files} files ({num_fragments} fragments/file)...')
    window['-PROGRESS-'].update(0, max=total_files)
    start_time = time.time()

    with open(dest_csv, 'w', newline='') as csvfile:
        csv_writer = csv.writer(csvfile)
        for i, filename in enumerate(regular_files):
            file_path = os.path.join(folder_path, filename)
            event, _ = window.read(timeout=0)
            if event in (psg.WIN_CLOSED, '-CNL-'):
                psg.popup("Cancelled", "The process was cancelled by the user during per-file extraction.")
                return False

            try:
                with open(file_path, 'rb') as file:
                    file_content = file.read()

                n_bytes = len(file_content)
                if n_bytes == 0:
                    skipped_files += 1
                    chunks = []
                elif n_bytes < fragment_size:
                    if pad_small_files:
                        pad_len = fragment_size - n_bytes
                        padding = bytes(random.randint(0, 255) for _ in range(pad_len))
                        chunks = [file_content + padding]
                    else:
                        skipped_files += 1
                        chunks = []
                else:
                    chunks = [
                        file_content[offset:offset + fragment_size]
                        for offset in range(0, n_bytes - fragment_size + 1, fragment_size)
                    ]

                if len(chunks) >= num_fragments:
                    selected_chunks = random.sample(chunks, num_fragments)
                    for chunk in selected_chunks:
                        csv_writer.writerow(list(chunk))
                    fragments_written += len(selected_chunks)
                    processed_files += 1
                elif n_bytes >= fragment_size:
                    skipped_files += 1
                elif pad_small_files and n_bytes > 0:
                    skipped_files += 1

                elapsed_time = time.time() - start_time
                progress_percent = (i + 1) / float(total_files)
                etr = (elapsed_time / progress_percent) - elapsed_time if progress_percent > 0 else None
                window['-PROGRESS-'].update(i + 1)
                window['-STATUS-'].update(
                    f'File {i + 1}/{total_files} — wrote {fragments_written} fragments'
                )
                window['-TIME-'].update(f"Elapsed: {format_time(elapsed_time)} | ETR: {format_time(etr)}")

            except Exception as e:
                psg.popup_error(f"Error processing file {file_path}: {e}")
                return False

    window['-STATUS-'].update('Completed successfully!')
    window['-PROGRESS-'].update(total_files)
    window['-TIME-'].update(f"Total Time: {format_time(time.time() - start_time)}")
    psg.popup(
        "Extraction Complete!",
        f"Extracted {fragments_written} fragments from {processed_files} files to:\n{dest_csv}\n\n"
        f"Files skipped (too small for {num_fragments} x {fragment_size}B): {skipped_files} out of {total_files} files.",
        title="Success",
    )
    return True


def extract_random_fragments_file(window, folder_path, fragment_size, num_fragments, dest_csv):
    """Extracts random fixed-size fragments from each file in `folder_path`."""
    return _extract_per_file(window, folder_path, fragment_size, num_fragments, dest_csv, pad_small_files=False)


def extract_random_fragments_file_random_pad(window, folder_path, fragment_size, num_fragments, dest_csv):
    """Extracts random fragments per file, padding files smaller than `fragment_size` to `L`."""
    return _extract_per_file(window, folder_path, fragment_size, num_fragments, dest_csv, pad_small_files=True)
