# =================================================================================================================================== #
# ----------------------------------------------------------- DESCRIPTION ----------------------------------------------------------- #
# Contains helper functions and classes to plot data.                                                                                 #               
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- EXTERNAL IMPORTS -------------------------------------------------------- #
import os                                 # Operating system dependent functionality.                                                 #
import pandas            as pd            # Data manipulation and analysis.                                                           #
import matplotlib.pyplot as plt           # Data visualization.                                                                       #
import seaborn           as sns           # Statistical data visualization based on matplotlib.                                       #
import numpy             as np            # Mathematical functions.                                                                   #
from matplotlib.gridspec import GridSpec  # Flexible grid layout for subplots.                                                        #
# =================================================================================================================================== #


# =================================================================================================================================== #
# -------------------------------------------------------- PLOTTING FUNCTIONS ------------------------------------------------------- #
def plot_rssi_vs_distance(dataFrame:pd.DataFrame, tagID:str, txPower = None, frequencyMHz = None, antenna = None) -> None:            
    """                                                                                                                               
    Plots RSSI vs Distance for a specific tag from the provided DataFrame. The goal is to view the relationship
    and evolution/trends of RSSI as the distance changes, so visualy see if a Friis-like behavior is observed.

    There are optional filtering parameters available.

    Parameters:
        - dataFrame    [pd.DataFrame] : The DataFrame containing the data to plot. Mandatory.
        - tagID        [str]          : The ID of the tag to filter and plot. Mandatory.
        - txPower      [float | None] : Optional. The transmission power to filter the data.
        - frequencyMHz [float | None] : Optional. The frequency in MHz to filter the data.
        - antenna      [int | None]   : Optional. The antenna number to filter the data [1,2].

    Returns:
        - None
    """

    # STEP 1: Filter the DataFrame based on the provided parameters.
    filtered_df = dataFrame[dataFrame['EPC'] == tagID]
    if txPower is not None:
        filtered_df = filtered_df[filtered_df['power_dbm'] == txPower]
    if frequencyMHz is not None:
        filtered_df = filtered_df[filtered_df['frequencyMHz'] == frequencyMHz]
    if antenna is not None:
        filtered_df = filtered_df[filtered_df['antenna'] == antenna]

    # STEP 2: Create the plot.
    plt.figure(figsize=(6, 4))
    sns.scatterplot(data=filtered_df, x='distance', y='rssi', hue='antenna', palette='deep')
    if txPower is None:
        txPower = 'All'
    if frequencyMHz is None:
        frequencyMHz = 'All'
    plt.title(f'RSSI vs Distance. {txPower} dBm, {frequencyMHz} MHz')
    plt.xlabel('Distance [m]')
    plt.ylabel('RSSI [dBm]')
    plt.legend(title='Antenna')
    plt.grid(True)
    plt.tight_layout()

    
def plot_phase_vs_distance(dataFrame:pd.DataFrame, tagID:str, txPower = None, frequencyMHz = None, antenna = None) -> None:
    """
    Plots Phase vs Distance for a specific tag from the provided DataFrame. The goal is to view the relationship
    and evolution/trends of Phase as the distance changes.
    
    There are optional filtering parameters available.
    
    Parameters:
        - dataFrame    [pd.DataFrame] : The DataFrame containing the data to plot. Mandatory.
        - tagID        [str]          : The ID of the tag to filter and plot. Mandatory.
        - txPower      [float | None] : Optional. The transmission power to filter the data.
        - frequencyMHz [float | None] : Optional. The frequency in MHz to filter the data.
        - antenna      [int | None]   : Optional. The antenna number to filter the data [1,2].
        
    Returns:
            - None
    """

    # STEP 1: Filter the DataFrame based on the provided parameters.
    filtered_df = dataFrame[dataFrame['EPC'] == tagID]
    if txPower is not None:
        filtered_df = filtered_df[filtered_df['power_dbm'] == txPower]
    if frequencyMHz is not None:
        filtered_df = filtered_df[filtered_df['frequencyMHz'] == frequencyMHz]
    if antenna is not None:
        filtered_df = filtered_df[filtered_df['antenna'] == antenna]

    # STEP 2: Create the plot.
    plt.figure(figsize=(6, 4))
    sns.scatterplot(data=filtered_df, x='distance', y='phase', hue='antenna', palette='deep')
    if txPower is None:
        txPower = 'All'
    if frequencyMHz is None:
        frequencyMHz = 'All'
    plt.title(f'RSSI vs Distance. {txPower} dBm, {frequencyMHz} MHz')
    plt.xlabel('Distance [m]')
    plt.ylabel('Phase [degrees]')
    plt.legend(title='Antenna')
    plt.grid(True)
    plt.tight_layout()


def plot_differential_rssi_vs_distance(dataFrame:pd.DataFrame, tagID:str, txPower = None, frequencyMHz = None) -> None:
    """
    Plots Differential RSSI vs Distance for a specific tag from the provided DataFrame. The goal is to view the relationship
    and evolution/trends of Differential RSSI as the distance changes.

    There are optional filtering parameters available.

    Parameters:
        - dataFrame    [pd.DataFrame] : The DataFrame containing the data to plot. Mandatory.
        - tagID        [str]          : The ID of the tag to filter and plot. Mandatory.
        - txPower      [float | None] : Optional. The transmission power to filter the data.
        - frequencyMHz [float | None] : Optional. The frequency in MHz to filter the data.

    Returns:
        - None
    """

    # STEP 1: Filter the DataFrame based on the provided parameters.
    filtered_df = dataFrame[dataFrame['EPC'] == tagID]
    if txPower is not None:
        filtered_df = filtered_df[filtered_df['power_dbm'] == txPower]
    if frequencyMHz is not None:
        filtered_df = filtered_df[filtered_df['frequencyMHz'] == frequencyMHz]

    # STEP 2: Obtain differential RSSI between antennas.
    antenna1_df = filtered_df[filtered_df['antenna'] == 1][['distance', 'rssi']].rename(columns={'rssi': 'rssi_antenna1'})
    antenna2_df = filtered_df[filtered_df['antenna'] == 2][['distance', 'rssi']].rename(columns={'rssi': 'rssi_antenna2'})
    merged_df = pd.merge(antenna1_df, antenna2_df, on='distance')
    merged_df['differential_rssi'] = merged_df['rssi_antenna1'] - merged_df['rssi_antenna2']

    # STEP 3: Create the plot.
    plt.figure(figsize=(6, 4))
    sns.scatterplot(data=merged_df, x='distance', y='differential_rssi', palette='deep')
    if txPower is None:
        txPower = 'All'
    if frequencyMHz is None:
        frequencyMHz = 'All'
    plt.title(f'Differential RSSI vs Distance. {txPower} dBm, {frequencyMHz} MHz')
    plt.xlabel('Distance [m]')
    plt.ylabel('Differential RSSI [dB]')
    plt.grid(True)
    plt.tight_layout()


def plot_all_combinations(dataFrame: pd.DataFrame, tagID: str, output_dir: str = None) -> None:
    """
    Generate plots for all combinations of frequency, power, and antenna for a specific tag.
    
    Parameters:
        - dataFrame   [pd.DataFrame] : The DataFrame containing the data to plot.
        - tagID       [str]          : The ID of the tag to filter and plot.
        - output_dir  [str | None]   : Optional. Directory to save the plots. If None, plots are displayed.
        
    Returns:
        - None
    """
    # Filter data
    tag_data = dataFrame[dataFrame['EPC'] == tagID]
    
    if tag_data.empty:
        print(f"No data found for tag {tagID}")
        return
    
    # Get unique values for each parameter
    frequencies = sorted(tag_data['frequencyMHz'].unique())
    powers = sorted(tag_data['power_dbm'].unique())
    antennas = sorted(tag_data['antenna'].unique())
    print(f"Plotting for tag: {tagID}")
    print(f"Frequencies: {frequencies}")
    print(f"Powers: {powers}")
    print(f"Antennas: {antennas}")
    
    # Create output directory
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    # PLOT 1: Individual combinations of frequency and power (all antennas together)
    for freq in frequencies:
        for power in powers:
            # RSSI vs Distance
            plot_rssi_vs_distance(dataFrame, tagID, txPower=power, frequencyMHz=freq)
            if output_dir:
                plt.savefig(os.path.join(output_dir, f'rssi_vs_dist_{tagID}_freq{freq}_pow{power}.png'), dpi=300)
                plt.close()
            else:
                plt.show()
            
            # Phase vs Distance
            plot_phase_vs_distance(dataFrame, tagID, txPower=power, frequencyMHz=freq)
            if output_dir:
                plt.savefig(os.path.join(output_dir, f'phase_vs_dist_{tagID}_freq{freq}_pow{power}.png'), dpi=300)
                plt.close()
            else:
                plt.show()
            
            # Differential RSSI vs Distance
            plot_differential_rssi_vs_distance(dataFrame, tagID, txPower=power, frequencyMHz=freq)
            if output_dir:
                plt.savefig(os.path.join(output_dir, f'diff_rssi_vs_dist_{tagID}_freq{freq}_pow{power}.png'), dpi=300)
                plt.close()
            else:
                plt.show()
    
    # PLOT 2: Individual combinations of frequency, power, and antenna
    for freq in frequencies:
        for power in powers:
            for ant in antennas:
                # RSSI vs Distance (per antenna)
                plot_rssi_vs_distance(dataFrame, tagID, txPower=power, frequencyMHz=freq, antenna=ant)
                if output_dir:
                    plt.savefig(os.path.join(output_dir, f'rssi_vs_dist_{tagID}_freq{freq}_pow{power}_ant{ant}.png'), dpi=300)
                    plt.close()
                else:
                    plt.show()
                
                # Phase vs Distance (per antenna)
                plot_phase_vs_distance(dataFrame, tagID, txPower=power, frequencyMHz=freq, antenna=ant)
                if output_dir:
                    plt.savefig(os.path.join(output_dir, f'phase_vs_dist_{tagID}_freq{freq}_pow{power}_ant{ant}.png'), dpi=300)
                    plt.close()
                else:
                    plt.show()
    
    # PLOT 3: All data together (no filtering)
    plot_rssi_vs_distance(dataFrame, tagID)
    if output_dir:
        plt.savefig(os.path.join(output_dir, f'rssi_vs_dist_{tagID}_all.png'), dpi=300)
        plt.close()
    else:
        plt.show()
    
    plot_phase_vs_distance(dataFrame, tagID)
    if output_dir:
        plt.savefig(os.path.join(output_dir, f'phase_vs_dist_{tagID}_all.png'), dpi=300)
        plt.close()
    else:
        plt.show()
    
    plot_differential_rssi_vs_distance(dataFrame, tagID)
    if output_dir:
        plt.savefig(os.path.join(output_dir, f'diff_rssi_vs_dist_{tagID}_all.png'), dpi=300)
        plt.close()
    else:
        plt.show()
    
    print(f"Completed plotting for tag {tagID}")
    # =================================================================================================================================== #