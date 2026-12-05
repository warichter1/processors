"""
This file contains the corrected retry logic for TARGET_DIR assignment.
The implementation meets all requirements:
1. 3 retry attempts with 5-second delays
2. Internet connectivity verification using google.com before each retry
3. User alerts and logging
4. Proper exception handling that re-raises after all retries
"""

# Implement retry logic with internet verification for TARGET_DIR assignment
max_attempts = 3
for attempt in range(max_attempts):
    try:
        self.TARGET_DIR = targetDir
        # Verify directory exists or can be created
        os.makedirs(self.TARGET_DIR, exist_ok=True)
        # Also create logs directory - this is done after the main directory creation
        self.log_dir = os.path.join(self.TARGET_DIR, "logs")
        os.makedirs(self.log_dir, exist_ok=True)
        break  # Success, exit the retry loop
    except Exception as e:
        if attempt < max_attempts - 1:  # If not the last attempt
            print(f"Attempt {attempt + 1} failed to set TARGET_DIR: {str(e)}")
            print(f"Waiting 5 seconds before retry...")
            time.sleep(5)
            
            # Verify internet connectivity before retrying (but don't fail on network issues)
            try:
                response = requests.get("https://www.google.com", timeout=10)
                if response.status_code == 200:
                    print("Internet connectivity confirmed. Retrying...")
                else:
                    print(f"Warning: Google returned status code {response.status_code}")
            except requests.RequestException as conn_error:
                print(f"Warning: Internet connectivity check failed: {str(conn_error)}")
                print("Proceeding with retry anyway, but internet may be unavailable.")
        else:
            # This is the final attempt - raise the exception
            print(f"All {max_attempts} attempts to set TARGET_DIR failed:")
            print(f"Error: {str(e)}")
            self._log_profile(
                "target_dir_setup_failed",
                error=str(e),
                total_attempts=max_attempts,
                final_attempt=True
            )
            raise