import requests

def send_attendance_to_backend(email, subject, enter_time):
    try:
        response = requests.post(
            "http://127.0.0.1:8000/attendance/from-camera",
            json={
                "email": email,
                "subject": subject,
                "enter_time": enter_time
            },
            timeout=3
        )

        if response.status_code != 200:
            print("❌ Ошибка backend:", response.status_code, response.text)
        else:
            print(f"✅ Посещаемость записана для {email}")

    except Exception as e:
        print("❌ Backend недоступен:", e)