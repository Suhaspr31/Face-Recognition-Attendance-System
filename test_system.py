# test_system.py
import requests
import os
import sqlite3

def test_system():
    base_url = "http://localhost:5000"
    
    # Test 1: Home page
    try:
        response = requests.get(base_url)
        assert response.status_code == 200
        print("✅ Home page accessible")
    except:
        print("❌ Home page not accessible")
        return False
    
    # Test 2: User check
    try:
        response = requests.get(f"{base_url}/check_users")
        data = response.json()
        print(f"✅ User check: {data}")
    except:
        print("❌ User check failed")
    
    # Test 3: Directory checks
    dirs_to_check = ["static/faces", "models", "Attendance"]
    for dir_path in dirs_to_check:
        if os.path.exists(dir_path):
            print(f"✅ Directory exists: {dir_path}")
        else:
            print(f"❌ Directory missing: {dir_path}")
    
    print("🎯 System basic checks complete!")
    return True

if __name__ == "__main__":
    test_system()
