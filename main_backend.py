# =================================================================================================================================== #
# ----------------------------------------------------------- DESCRIPTION ----------------------------------------------------------- #
# Main function of the Back-End. Currently, it is a Back-End MQTT subscriber for the RFID Sensor System. It receives processed RFID   #
# measuremnts from the Front-End and displays results. Future extensions will include the VWC estimation NN inference.                #
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- EXTERNAL IMPORTS -------------------------------------------------------- #
import json                      # JSON operations.                                                                                   #
from   datetime import datetime  # Date and time handling.                                                                            # 
import paho.mqtt.client as mqtt  # MQTT client for communication.                                                                     #
# =================================================================================================================================== #


# =================================================================================================================================== #
# ---------------------------------------------------------- CONFIGURATION ---------------------------------------------------------- #
BACKEND_MQTT_BROKER    = "localhost"                 # Back-End IP address (MQTT broker)                                              #
BACKEND_MQTT_PORT      = 1883                        # MQTT port for Back-End                                                         #
FRONTEND_TOPIC         = "rfid/processed_data"       # Topic where Front-End publishes                                                #
BACKEND_RESPONSE_TOPIC = "rfid/distance_estimation"  # Topic for sending results back                                                 #                            
# =================================================================================================================================== #


# =================================================================================================================================== #
# ---------------------------------------------------------- CONFIGURATION ---------------------------------------------------------- #
class RFIDBackend:
    """
    Backend processor for RFID data visualization, and VWC estimation (future).
    """
    
    def __init__(self, broker: str, port: int):
        """
        Initialize backend processor
        
        Parameters:
            - broker [str]: MQTT broker IP address
            - port   [int]: MQTT broker port
        """
        self.broker = broker
        self.port   = port
        self.client = None
        self.measurement_count = 0
    
    def on_connect(self, client, userdata, flags, reason_code, properties=None):
        """
        Callback when connected to MQTT broker. It subscribes to the frontend topic.
        
        Parameters:
            - client [paho.mqtt.client.Client]: MQTT client instance
            - userdata: User data (not used)
            - flags: Response flags (not used)
            - reason_code [int]: Connection result code
            - properties: MQTT v5 properties (not used)
        """
        print(f"[Backend] Connected to MQTT broker with code: {reason_code}")
        client.subscribe(FRONTEND_TOPIC)
        print(f"[Backend] Subscribed to topic: {FRONTEND_TOPIC}")
    
    def on_message(self, client, userdata, msg):
        """
        Callback when message received from frontend.
        
        Parameters:
            - client [paho.mqtt.client.Client]: MQTT client instance
            - userdata: User data (not used)
            - msg [paho.mqtt.client.MQTTMessage]: Incoming MQTT message
        """
        try:
            # Parse incoming message
            data = json.loads(msg.payload.decode())
            print("\n" + "="*70)
            print(f"[Backend] Received measurement #{self.measurement_count + 1}")
            print("="*70)
            
            # Extract grouped data
            grouped_data = data.get('grouped_data', [])
            metadata     = data.get('metadata', {})
            
            print(f"Timestamp: {metadata.get('timestamp', 'N/A')}")
            print(f"Tag ID: {metadata.get('tag_id', 'N/A')}")
            print(f"Total measurements collected: {metadata.get('total_measurements', 0)}")
            print(f"Measurement duration: {metadata.get('duration', 0)} seconds")
            print(f"Total groups: {len(grouped_data)}")
            print("-" * 70)
            
            # Display each group
            results = []
            for i, group in enumerate(grouped_data, 1):
                results.append({
                    'antenna': group['antenna'],
                    'channel': group['channel'],
                    'power': group['power'],
                    'rssi_mean': group['rssi_mean'],
                    'rssi_std': group.get('rssi_std', 0),
                    'phase_mean': group['phase_mean'],
                    'phase_std': group.get('phase_std', 0),
                    'sample_count': group['count']
                })
                
                # Display results
                print(f"Group {i}:")
                print(f"  Antenna: {group['antenna']} | Channel: {group['channel']} MHz | "
                      f"Power: {group['power']:.1f} dBm")
                print(f"  RSSI: {group['rssi_mean']:.2f} ± {group.get('rssi_std', 0):.2f} dBm")
                print(f"  Phase: {group['phase_mean']:.2f} ± {group.get('phase_std', 0):.2f}°")
                print(f"  Samples: {group['count']}")
                print("-" * 70)
            
            # Send acknowledgment back to frontend
            response = {
                'timestamp': datetime.now().isoformat(),
                'measurement_id': self.measurement_count,
                'status': 'received',
                'groups_processed': len(grouped_data),
                'metadata': metadata
            }
            
            client.publish(BACKEND_RESPONSE_TOPIC, json.dumps(response))
            print(f"[Backend] Acknowledgment sent to {BACKEND_RESPONSE_TOPIC}")
            print(f"[Backend] Successfully processed {len(grouped_data)} groups")
            
            self.measurement_count += 1
            
        except Exception as e:
            print(f"[Backend] Error processing message: {e}")
            import traceback
            traceback.print_exc()
    
    def run(self):
        """
        Start the backend MQTT client
        """
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        self.client.on_connect = self.on_connect
        self.client.on_message = self.on_message
        
        print(f"[Backend] Connecting to MQTT broker at {self.broker}:{self.port}...")
        self.client.connect(self.broker, self.port, 60)
        
        print("[Backend] Backend ready. Waiting for measurements...")
        print("[Backend] (Neural network disabled - displaying raw data)")
        print("="*70)
        
        try:
            self.client.loop_forever()
        except KeyboardInterrupt:
            print("\n[Backend] Shutting down...")
            self.client.disconnect()
# =================================================================================================================================== #


# =================================================================================================================================== #
# ---------------------------------------------------------- MAIN FUNCTION ---------------------------------------------------------- #
if __name__ == "__main__":
    # Run the backend
    backend = RFIDBackend(
        broker=BACKEND_MQTT_BROKER,
        port=BACKEND_MQTT_PORT
    )
    backend.run()
# =================================================================================================================================== #