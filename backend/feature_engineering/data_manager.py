# =================================================================================================================================== #
# ----------------------------------------------------------- DESCRIPTION ----------------------------------------------------------- #
# Contains helper functions and classes to manage real data.                                                                          #
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- EXTERNAL IMPORTS -------------------------------------------------------- #
import os                                       # Operating system dependent functionality.                                           #
import re                                       # Regular expression operations.                                                      #
import pandas          as pd                    # Data manipulation and analysis.                                                     #
import numpy           as np                    # Mathematical functions.                                                             #
import scipy.constants as sc                    # Physical and mathematical constants.                                                #
# =================================================================================================================================== #


# =================================================================================================================================== #
# ------------------------------------------------- CONVERSIONS & PARAMETER EXTRACTIONS --------------------------------------------- #
#   ----------------------------------------------------- FREQUENCY CONVERSIONS ---------------------------------------------------   #
def MHz_to_Hz(frequency: float) -> float:                                                                                             #
    """                                                                                                                               #                                   
    Convert the frequency from MHz to Hz.                                                                                             #
                                                                                                                                      #
    Parameters:                                                                                                                       #
        frequency [float]: The frequency to convert from MHz to Hz.                                                                   #
                                                                                                                                      #
    Returns:                                                                                                                          #
        The frequency in Hz. [float]                                                                                                  #
    """                                                                                                                               #
    return frequency * 1e6                                                                                                            #
                                                                                                                                      #
def get_lambda(frequency: float) -> float:                                                                                            #
    """                                                                                                                               #
    Calculate the wavelength (lambda) from the frequency.                                                                             #
                                                                                                                                      #
    Parameters:                                                                                                                       #
        frequency [float]: The frequency to calculate the wavelength from [Hz].                                                       #
                                                                                                                                      #
    Returns:                                                                                                                          #
        The wavelength (lambda) from the frequency. [float]                                                                           #
    """                                                                                                                               #
    return sc.speed_of_light / frequency                                                                                              #
#   ------------------------------------------------------- POWER CONVERSIONS -----------------------------------------------------   #
def dB_to_dBm(power: float) -> float:                                                                                                 #
    """                                                                                                                               #
    Convert the power from dB to dBm.                                                                                                 #
                                                                                                                                      # 
    Parameters:                                                                                                                       #
        power [float]: The power to convert from dB to dBm.                                                                           #
                                                                                                                                      #       
    Returns:                                                                                                                          #
        The power in dBm. [float]                                                                                                     #
    """                                                                                                                               #
    return power + 30                                                                                                                 #
                                                                                                                                      #
def dBm_to_dB(power: float) -> float:                                                                                                 #
    """                                                                                                                               #
    Convert the power from dBm to dB.                                                                                                 #
                                                                                                                                      # 
    Parameters:                                                                                                                       #
        power [float]: The power to convert from dBm to dB.                                                                           #
                                                                                                                                      #
    Returns:                                                                                                                          #
        The power in dB. [float]                                                                                                      #
    """                                                                                                                               #
    return power - 30                                                                                                                 #
                                                                                                                                      #
def dBm_to_W(power: float) -> float:                                                                                                  #
    """                                                                                                                               #
    Convert the power from dBm to W.                                                                                                  #
                                                                                                                                      #
    Parameters:                                                                                                                       #
        power [float]: The power to convert from dBm to W.                                                                            #
                                                                                                                                      #
    Returns:                                                                                                                          #
        The power in W. [float]                                                                                                       #
    """                                                                                                                               #
    return 10 ** (power / 10) / 1000                                                                                                  #
# =================================================================================================================================== #


def process_file(file_path, data_list) -> None:
    """
    Process a single file and add all its data points to the appropriate list. 

    Parameters:
        - file_path [str]: Path to the CSV file to process.
        - data_list [list]: List to append processed data points.

    Returns:
        - None: The function modifies data_list in place.
    """
    try:
        # Extract metadata from filename
        filename = os.path.basename(file_path)
        # Parse filename: YYYYMMDD_FFF.F_D.DDD_L.LLL_W.WWW.csv
        pattern = r'(\d{8})_(\d+\.\d+)_(\d+\.\d+)_(\d+\.\d+)_([+-]?\d+\.\d+)\.csv'
        match   = re.match(pattern, filename)
        if not match:
            print(f"Warning: Filename {filename} doesn't match expected pattern.")
            return 
        date_str, freq_str, dist_str, spacing_str, width_str = match.groups()
        # Convert to appropriate types
        frequency       = MHz_to_Hz(float(freq_str)) # Convert MHz to Hz
        distance        = float(dist_str)            # Vertical distance in meters
        antenna_spacing = float(spacing_str)         # Inter-antenna spacing in meters
        width           = float(width_str)           # Horizontal offset in meters
        power           = 29.2                       # Default power
        # Read the CSV file
        df = pd.read_csv(file_path)
        # Check for required columns
        required_cols = ['peakRssi', 'phase', 'channel', 'idHex', 'antenna']
        if not all(col in df.columns for col in required_cols):
            missing = [col for col in required_cols if col not in df.columns]
            print(f"Warning: Missing columns {missing} in {filename}")
            return 
        # For each row in the CSV, create a data point
        for _, row in df.iterrows():
            # Create a row with metadata and measurements
            row_data = {
                'EPC': row['idHex'].strip(),
                'rssi': row['peakRssi'],
                'phase': row['phase'],
                'frequency': row['channel'],
                'frequencyHz': frequency,
                'frequencyMHz': float(freq_str),
                'antenna': row['antenna'],
                'distance': distance,
                'antenna_spacing': antenna_spacing,
                'width': width,
                'power_dbm': power,
                'filename': filename,
                'date': date_str
            }
            data_list.append(row_data)
    except Exception as e:
        print(f"Error processing {file_path}: {e}")


def load_measurements(data_directory:str) -> pd.DataFrame:
    """
    Load real dataset (measurements) from the obtained CSV files in the specified directory.

    Parameters:
        data_directory [str]: Path to the directory containing the CSV files.

    Returns:
        A DataFrame containing all the measurements from the CSV files. [pd.DataFrame]
    """

    # STEP 1: Initialize a list with all CSV file paths
    csv_files = [os.path.join(data_directory, f) for f in os.listdir(data_directory) if f.endswith('.csv')]

    # STEP 2: Initialize an empty list to hold all data points
    all_data = []

    # STEP 3: Process each file and collect data points
    for file_path in csv_files:
        process_file(file_path, all_data)

    # STEP 4: Convert the list of data points to a DataFrame
    measurements_df = pd.DataFrame(all_data)

    return measurements_df 
