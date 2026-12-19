import pandas as pd
import os

class DataLoader:
    def __init__(self, args, logger=None):
        self.args = args
        self.logger = logger
        # Get pcap base path from command line argument or use default, expand tilde
        self.base_pcap_path = os.path.expanduser(getattr(args, 'pcap_base_path', '~/Pcap'))
        
    def load_data(self):
        """Load and preprocess dataset based on arguments"""
        # Load dataset based on arguments (hardcoded to dataset 1)
        # Map trace number to filename
        filename = f"{self.args.trace}.csv"
        dataset = self._load_dataset_file(filename)
        
        # Remove columns
        rem = ['No.', 'Time', 'Protocol', 'Length', 'Info'] 
        remove = ['No.', 'Source', 'Destination', 'Protocol', 'Length', 'Info']
        
        # Create value dataframe (time information)
        value = dataset.copy()
        value.drop(remove, axis=1, inplace=True)
        
        # First-arrival time of every flow over the full trace (used only to decide
        # which flows were already observed before the replay window starts).
        first_seen = dataset.groupby(['Source', 'Destination'], sort=False)['Time'].min()

        # Create main dataset
        dataset.drop(rem, axis=1, inplace=True)
        table = dataset.drop_duplicates()
        table = table.assign(
            first_seen_time=[first_seen[(s, d)] for s, d in zip(table['Source'], table['Destination'])]
        )
        
        # Create controller table with clear column structure
        controller_table = self._create_controller_table(table)
        
        # Create switch table
        switch_table = self._create_switch_table()

        replay_dataset, replay_value = self._prepare_replay_data(dataset, value)
        
        return controller_table, switch_table, replay_dataset, replay_value
    
    def _load_dataset_file(self, filename):
        """Load dataset file with simple path handling"""
        # Try common locations
        possible_paths = [
            filename,  # Current directory
            os.path.join(self.base_pcap_path, filename),  # Base pcap path
            os.path.join('..', 'Pcap', filename),  # Parent Pcap directory
        ]
        
        for file_path in possible_paths:
            if os.path.exists(file_path):
                if self.logger:
                    self.logger.info(f"Loading dataset from: {file_path}")
                return pd.read_csv(file_path)
        
        raise FileNotFoundError(
            f"Could not find dataset file '{filename}' in any of these locations:\n" +
            "\n".join(f"  - {path}" for path in possible_paths) +
            f"\n\nPlease ensure the file exists or set the correct base path using --pcap_base_path"
        )
    
    def _create_controller_table(self, table):
        """Create controller table with clear, readable column structure"""
        # Start with the base table
        controller_table = table.copy()
        
        # Add flow tracking columns with clear names
        controller_table['hit_count'] = 0
        controller_table['miss_count'] = 0
        
        # Sort controller table based on SDN mode
        if self.args.ordering == "trace":
            pass
        elif self.args.ordering == "source":
            controller_table = controller_table.sort_values(by='Source', ascending=True)
        elif self.args.ordering == "destination":
            controller_table = controller_table.sort_values(by='Destination', ascending=True)
        elif self.args.ordering in ("trace_source", "trace_destination"):
            # Causal trace ordering: flows observed before the replay window keep their
            # first-arrival (trace) order; flows not yet observed carry no timing
            # information and are appended sorted by address only.
            trace_start = float(getattr(self.args, "trace_start_time", 0.0))
            seen_mask = controller_table['first_seen_time'].astype(float) < trace_start
            seen = controller_table.loc[seen_mask]
            unseen = controller_table.loc[~seen_mask]
            if self.args.ordering == "trace_source":
                unseen = unseen.sort_values(by=['Source', 'Destination'], ascending=True, kind='mergesort')
            else:
                unseen = unseen.sort_values(by=['Destination', 'Source'], ascending=True, kind='mergesort')
            if self.logger:
                self.logger.info(
                    f"Causal ordering '{self.args.ordering}': {len(seen)} flows seen before "
                    f"{trace_start:.1f}s (trace order), {len(unseen)} unseen flows (address order)"
                )
            controller_table = pd.concat([seen, unseen])

        controller_table = controller_table.drop(columns=['first_seen_time'])
        
        # Add performance tracking columns
        controller_table['accumulated_reward'] = 0.0
        controller_table['total_packet_count'] = 0
        controller_table['was_hit_this_iteration'] = 0
        controller_table['spatial_reward_component'] = 0.0
        controller_table['is_speculated_flow'] = 0
        
        return controller_table.reset_index(drop=True)
    
    def _prepare_replay_data(self, dataset, value):
        """Slice packet replay to [trace_start_time, trace_start_time + simulation_time].

        Controller-table generation uses the full trace; only replay data is windowed.
        """
        trace_start = float(getattr(self.args, "trace_start_time", 0.0))
        sim_end = trace_start + float(self.args.simulation_time)

        time_col = value.iloc[:, 0].astype(float)
        mask = time_col >= trace_start
        replay_dataset = dataset.loc[mask].reset_index(drop=True)
        replay_value = value.loc[mask].reset_index(drop=True)

        if replay_dataset.empty:
            raise ValueError(
                f"No packets found at or after trace_start_time={trace_start}. "
                f"Trace time range is [{time_col.min():.6f}, {time_col.max():.6f}]."
            )

        if self.logger:
            replay_end = float(replay_value.iloc[-1].iloc[0])
            self.logger.info(
                f"Replay window: {trace_start:.6f}s to {sim_end:.6f}s "
                f"({len(replay_dataset)} packets, last packet at {replay_end:.6f}s)"
            )

        return replay_dataset, replay_value

    def _create_switch_table(self):
        """Create switch table with clear column structure"""
        switch_table = pd.DataFrame({
            'Source': [],
            'Destination': [],
            'flow_age': [],
            'is_speculative': [],  # Add is_speculative column by default
            'hit_count': []  # Add this line
        })
        return switch_table
    

