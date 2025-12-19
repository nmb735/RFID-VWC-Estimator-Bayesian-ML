# =================================================================================================================================== #
# ----------------------------------------------------------- DESCRIPTION ----------------------------------------------------------- #
# Main function of the Back-End. Currently, it is a Back-End MQTT subscriber for the RFID Sensor System. It receives processed RFID   #
# measurements and distance estimates from the Front-End and displays results.                                                        #
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- EXTERNAL IMPORTS -------------------------------------------------------- #
import json                      # JSON operations.                                                                                   #
from   datetime import datetime  # Date and time handling.                                                                            # 
import paho.mqtt.client as mqtt  # MQTT client for communication.                                                                     #
# =================================================================================================================================== #


# =================================================================================================================================== #
# ---------------------------------------------------------- CONFIGURATION ---------------------------------------------------------- #
BACKEND_MQTT_BROKER = "localhost"                    # Back-End IP address (MQTT broker)                                              #
BACKEND_MQTT_PORT   = 1883                           # MQTT port for Back-End                                                         #
FRONTEND_TOPIC      = "rfid/distance_estimation"     # ✓ FIXED: Match frontend's BACKEND_TOPIC                                        #
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- BACKEND CLASS ----------------------------------------------------------- #
class RFIDBackend:
    """
    Backend processor for RFID data visualization and distance estimation display.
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
        self.cycle_count = 0
    
    def on_connect(self, client, userdata, flags, reason_code, properties=None):
        """
        Callback when connected to MQTT broker. It subscribes to the frontend topic.
        """
        print(f"[Backend] Connected to MQTT broker: {reason_code}")
        client.subscribe(FRONTEND_TOPIC)
        print(f"[Backend] ✓ Subscribed to topic: {FRONTEND_TOPIC}")
        print(f"[Backend] Waiting for measurements from frontend...\n")
    
    def on_message(self, client, userdata, msg):
        """
        Callback when message received from frontend.
        Displays distance estimation and grouped data.
        """
        try:
            # Parse incoming message
            data = json.loads(msg.payload.decode())
            
            self.cycle_count += 1
            
            print("="*70)
            print(f"[Backend] RECEIVED CYCLE #{data.get('cycle', self.cycle_count)}")
            print(f"[Backend] Timestamp: {data.get('timestamp', 'N/A')}")
            print("="*70)
            
            # Extract components
            grouped_data = data.get('grouped_data', [])
            inference    = data.get('inference')
            metadata     = data.get('metadata', {})
            
            # ========== DISTANCE ESTIMATION RESULTS ==========
            if inference:
                print("\n🎯 DISTANCE ESTIMATION:")
                print(f"  Estimated Distance: {inference['distance_cm']:.1f} cm ({inference['distance_meters']:.3f} m)")
                print(f"  Inference Time:     {inference['inference_time_ms']:.2f} ms")
            else:
                print("\n⚠ No distance estimation available")
            
            # ========== METADATA ==========
            print("\n📊 MEASUREMENT METADATA:")
            print(f"  Tag ID:              {metadata.get('tag_id', 'N/A')}")
            print(f"  Total Measurements:  {metadata.get('total_measurements', 0)}")
            print(f"  Measurement Duration: {metadata.get('duration', 0)}s")
            print(f"  Groups Received:     {len(grouped_data)}")
            
            # Frontend timing info
            frontend_timing = metadata.get('frontend_timing', {})
            if frontend_timing:
                print(f"\n⏱️  FRONTEND TIMING:")
                print(f"  Collection:  {frontend_timing.get('collection_time', 0):.3f}s")
                print(f"  Grouping:    {frontend_timing.get('grouping_time', 0):.2f}ms")
                print(f"  Inference:   {frontend_timing.get('inference_time', 0):.2f}ms")
            
            # ========== GROUPED DATA DETAILS ==========
            if grouped_data:
                print(f"\n📡 RFID MEASUREMENT GROUPS:")
                print("-" * 70)
                for i, group in enumerate(grouped_data, 1):
                    print(f"Group {i}:")
                    print(f"  Antenna {group['antenna']} | "
                          f"Channel {group['channel']:.1f} MHz")
                    print(f"  RSSI:  {group['rssi_mean']:6.2f} ± {group['rssi_std']:5.2f} dBm")
                    print(f"  Phase: {group['phase_mean']:6.2f} ± {group['phase_std']:5.2f}°")
                    print(f"  Samples: {group['count']}")
                    print("-" * 70)
            
            print(f"[Backend] ✓ Successfully processed cycle #{data.get('cycle', self.cycle_count)}")
            print("="*70 + "\n")
            
        except Exception as e:
            print(f"[Backend] ✗ Error processing message: {e}")
            import traceback
            traceback.print_exc()
    
    def run(self):
        """
        Start the backend MQTT client
        """
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        self.client.on_connect = self.on_connect
        self.client.on_message = self.on_message
        
        print("="*70)
        print("RFID Backend - Distance Estimation Receiver")
        print("="*70)
        print(f"Broker: {self.broker}:{self.port}")
        print(f"Topic:  {FRONTEND_TOPIC}")
        print("="*70)
        
        print(f"\n[Backend] Connecting to MQTT broker...")
        self.client.connect(self.broker, self.port, 60)
        
        try:
            self.client.loop_forever()
        except KeyboardInterrupt:
            print("\n\n" + "="*70)
            print("BACKEND SHUTDOWN")
            print("="*70)
            print(f"Total cycles received: {self.cycle_count}")
            print("="*70)
            print("\n[Backend] Disconnecting...")
            self.client.disconnect()
            print("[Backend] Stopped cleanly.")
# =================================================================================================================================== #


# =================================================================================================================================== #
# ---------------------------------------------------------- MAIN FUNCTION ---------------------------------------------------------- #
if __name__ == "__main__":
    backend = RFIDBackend(
        broker=BACKEND_MQTT_BROKER,
        port=BACKEND_MQTT_PORT
    )
    backend.run()
# =================================================================================================================================== #