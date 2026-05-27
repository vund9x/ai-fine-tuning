# python-dotenv qwen-agent

from qwen_agent.agents import Assistant
from qwen_agent.tools.base import BaseTool, register_tool
from qwen_agent.utils.output_beautify import typewriter_print
import json5
import datetime
from zoneinfo import ZoneInfo
import sys
import requests


# Tạo custom tool để lấy thời gian
@register_tool("get_current_time")
class GetCurrentTime(BaseTool):
    description = "Lấy thời gian hiện tại của một quốc gia/khu vực cụ thể hoặc nhiều quốc gia"
    parameters = [
        {
            "name": "locations",
            "type": "string",
            "description": 'Tên quốc gia hoặc khu vực cần lấy thời gian, có thể là một địa điểm hoặc nhiều địa điểm cách nhau bằng dấu phẩy. Ví dụ: "Vietnam", "USA,Japan,UK" hoặc để trống để lấy thời gian địa phương',
            "required": False,
        }
    ]

    def __init__(self, cfg=None):  # Thêm tham số cfg với giá trị mặc định
        super().__init__(cfg)  # Gọi constructor của class cha
        # Mapping các quốc gia phổ biến với timezone tương ứng
        self.country_timezones = {
            "vietnam": "Asia/Ho_Chi_Minh",
            "việt nam": "Asia/Ho_Chi_Minh",
            "vn": "Asia/Ho_Chi_Minh",
            "china": "Asia/Shanghai",
            "trung quốc": "Asia/Shanghai",
            "cn": "Asia/Shanghai",
            "korea": "Asia/Seoul",
            "hàn quốc": "Asia/Seoul",
            "kr": "Asia/Seoul",
            "dubai": "Asia/Dubai",
        }

        # Mapping tên quốc gia tiếng Việt
        self.country_names_vi = {
            "Asia/Ho_Chi_Minh": "Việt Nam",
            "America/New_York": "Hoa Kỳ (New York)",
            "Asia/Tokyo": "Nhật Bản",
            "Europe/London": "Anh",
            "Asia/Shanghai": "Trung Quốc",
            "Asia/Seoul": "Hàn Quốc",
            "Asia/Bangkok": "Thái Lan",
            "Asia/Singapore": "Singapore",
            "Asia/Kuala_Lumpur": "Malaysia",
            "Asia/Jakarta": "Indonesia",
            "Asia/Manila": "Philippines",
            "Australia/Sydney": "Úc",
            "Asia/Kolkata": "Ấn Độ",
            "Europe/Berlin": "Đức",
            "Europe/Paris": "Pháp",
            "Europe/Moscow": "Nga",
            "America/Sao_Paulo": "Brazil",
            "America/Toronto": "Canada",
            "America/Mexico_City": "Mexico",
            "Asia/Dubai": "Các Tiểu Vương quốc Ả Rập Thống nhất (Dubai)",
        }

    def get_timezone_from_location(self, location: str) -> str:
        """Chuyển đổi tên quốc gia thành timezone"""
        location_lower = location.lower().strip()
        return self.country_timezones.get(location_lower, location)

    def format_time_for_timezone(self, timezone_str: str) -> dict:
        """Lấy thời gian cho một timezone cụ thể sử dụng zoneinfo"""
        try:
            # Tạo timezone object bằng zoneinfo
            try:
                # Thử tạo ZoneInfo trực tiếp
                tz = ZoneInfo(timezone_str)
            except Exception:
                # Nếu không thành công, thử tìm trong mapping
                tz_mapped = self.get_timezone_from_location(timezone_str)
                try:
                    tz = ZoneInfo(tz_mapped)
                    timezone_str = tz_mapped
                except Exception:
                    return {"location": timezone_str, "error": f"Không tìm thấy timezone cho: {timezone_str}"}

            # Lấy thời gian hiện tại theo timezone
            current_time = datetime.datetime.now(tz)

            # Định dạng thời gian
            weekdays = {
                "Monday": "Thứ Hai",
                "Tuesday": "Thứ Ba",
                "Wednesday": "Thứ Tư",
                "Thursday": "Thứ Năm",
                "Friday": "Thứ Sáu",
                "Saturday": "Thứ Bảy",
                "Sunday": "Chủ Nhật",
            }

            months = {
                "January": "Tháng 1",
                "February": "Tháng 2",
                "March": "Tháng 3",
                "April": "Tháng 4",
                "May": "Tháng 5",
                "June": "Tháng 6",
                "July": "Tháng 7",
                "August": "Tháng 8",
                "September": "Tháng 9",
                "October": "Tháng 10",
                "November": "Tháng 11",
                "December": "Tháng 12",
            }

            weekday_en = current_time.strftime("%A")
            month_en = current_time.strftime("%B")

            weekday_vi = weekdays.get(weekday_en, weekday_en)
            month_vi = months.get(month_en, month_en)

            # Tên quốc gia hiển thị
            display_name = self.country_names_vi.get(timezone_str, timezone_str)

            return {
                "location": display_name,
                "timezone": timezone_str,
                "date": f"{weekday_vi}, ngày {current_time.day} {month_vi} năm {current_time.year}",
                "time": current_time.strftime("%H:%M:%S"),
                "utc_offset": current_time.strftime("%z"),
                "timezone_name": current_time.strftime("%Z"),
                "full_datetime": current_time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                "is_dst": current_time.dst() is not None and current_time.dst().total_seconds() > 0,
            }

        except Exception as e:
            return {"location": timezone_str, "error": f"Lỗi khi lấy thời gian: {str(e)}"}

    def call(self, params: str, **kwargs) -> str:
        try:
            # Parse parameters
            if params:
                params_dict = json5.loads(params)
                locations_input = params_dict.get("locations", "").strip()
            else:
                locations_input = ""

            # Nếu không có input, lấy thời gian địa phương
            if not locations_input:
                local_time = datetime.datetime.now()

                # Thêm thông tin timezone địa phương nếu có thể
                try:
                    tz_name = local_time.astimezone().strftime("%Z")
                    utc_offset = local_time.astimezone().strftime("%z")
                except Exception:
                    tz_name = "Local"
                    utc_offset = ""

                return json5.dumps(
                    {
                        "location": "Địa phương",
                        "current_time": local_time.strftime("%Y-%m-%d %H:%M:%S"),
                        "timezone": tz_name,
                        "utc_offset": utc_offset,
                        "note": "Thời gian hệ thống địa phương",
                    },
                    ensure_ascii=False,
                )

            # Xử lý nhiều địa điểm
            locations = [loc.strip() for loc in locations_input.split(",")]
            results = []

            for location in locations:
                if location:
                    time_info = self.format_time_for_timezone(location)
                    results.append(time_info)

            # Trả về kết quả
            if len(results) == 1:
                return json5.dumps(results[0], ensure_ascii=False)
            else:
                return json5.dumps(
                    {
                        "multiple_locations": True,
                        "times": results,
                        "total_locations": len(results),
                        "note": "Sử dụng zoneinfo (Python 3.9+)",
                    },
                    ensure_ascii=False,
                )

        except Exception as e:
            return json5.dumps(
                {
                    "error": f"Lỗi xử lý: {str(e)}",
                    "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
                    "supported_locations": list(self.country_timezones.keys())[:10],
                },
                ensure_ascii=False,
            )


# Tạo custom tool để lấy thời tiết từ Open-Meteo
@register_tool("get_current_weather")
class GetCurrentWeather(BaseTool):
    description = "Lấy thông tin thời tiết hiện tại tại một địa điểm cụ thể sử dụng Open-Meteo API"
    parameters = [
        {
            "name": "location",
            "type": "string",
            "description": 'Tên thành phố hoặc địa điểm cần lấy thời tiết, ví dụ: "Hà Nội", "Ho Chi Minh City", "New York"',
            "required": True,
        }
    ]

    def call(self, params: str, **kwargs) -> str:
        try:
            # Parse parameters
            params_dict = json5.loads(params)
            location = params_dict.get("location", "")

            # Sử dụng geocoding để lấy tọa độ từ tên địa điểm
            geocoding_url = (
                f"https://geocoding-api.open-meteo.com/v1/search?name={location}&count=1&language=vi&format=json"
            )
            geo_response = requests.get(geocoding_url, timeout=10)

            if geo_response.status_code != 200:
                return json5.dumps(
                    {
                        "error": f"Không thể tìm thấy tọa độ cho địa điểm: {location}",
                        "status_code": geo_response.status_code,
                    },
                    ensure_ascii=False,
                )

            geo_data = geo_response.json()
            if not geo_data.get("results"):
                return json5.dumps(
                    {
                        "error": f"Không tìm thấy địa điểm: {location}",
                        "suggestion": "Vui lòng thử với tên địa điểm khác hoặc bao gồm tên quốc gia",
                    },
                    ensure_ascii=False,
                )

            # Lấy tọa độ đầu tiên
            place = geo_data["results"][0]
            latitude = place["latitude"]
            longitude = place["longitude"]
            place_name = place["name"]
            country = place.get("country", "")

            # Gọi API thời tiết Open-Meteo
            weather_url = f"https://api.open-meteo.com/v1/forecast?latitude={latitude}&longitude={longitude}&current=temperature_2m,relative_humidity_2m,apparent_temperature,is_day,precipitation,rain,showers,snowfall,weather_code,cloud_cover,pressure_msl,surface_pressure,wind_speed_10m,wind_direction_10m,wind_gusts_10m&timezone=auto"

            weather_response = requests.get(weather_url, timeout=10)

            if weather_response.status_code == 200:
                weather_data = weather_response.json()
                current = weather_data["current"]

                # Chuyển đổi weather_code thành mô tả thời tiết
                weather_descriptions = {
                    0: "Trời quang đãng",
                    1: "Chủ yếu quang đãng",
                    2: "Một phần có mây",
                    3: "U ám",
                    45: "Sương mù",
                    48: "Sương mù đóng băng",
                    51: "Mưa phùn nhẹ",
                    53: "Mưa phùn vừa",
                    55: "Mưa phùn nặng",
                    56: "Mưa phùn đóng băng nhẹ",
                    57: "Mưa phùn đóng băng nặng",
                    61: "Mưa nhẹ",
                    63: "Mưa vừa",
                    65: "Mưa to",
                    66: "Mưa đóng băng nhẹ",
                    67: "Mưa đóng băng nặng",
                    71: "Tuyết rơi nhẹ",
                    73: "Tuyết rơi vừa",
                    75: "Tuyết rơi to",
                    77: "Tuyết hạt",
                    80: "Mưa rào nhẹ",
                    81: "Mưa rào vừa",
                    82: "Mưa rào to",
                    85: "Tuyết rào nhẹ",
                    86: "Tuyết rào to",
                    95: "Dông",
                    96: "Dông có mưa đá nhẹ",
                    99: "Dông có mưa đá to",
                }

                weather_code = current.get("weather_code", 0)
                weather_desc = weather_descriptions.get(weather_code, "Không xác định")

                # Xác định thời gian trong ngày
                time_of_day = "Ban ngày" if current.get("is_day") == 1 else "Ban đêm"

                weather_info = {
                    "location": f"{place_name}, {country}",
                    "coordinates": f"{latitude:.2f}, {longitude:.2f}",
                    "temperature": f"{current.get('temperature_2m', 'N/A')}°C",
                    "feels_like": f"{current.get('apparent_temperature', 'N/A')}°C",
                    "description": weather_desc,
                    "time_of_day": time_of_day,
                    "humidity": f"{current.get('relative_humidity_2m', 'N/A')}%",
                    "pressure": f"{current.get('pressure_msl', 'N/A')} hPa",
                    "wind_speed": f"{current.get('wind_speed_10m', 'N/A')} km/h",
                    "wind_direction": f"{current.get('wind_direction_10m', 'N/A')}°",
                    "wind_gusts": f"{current.get('wind_gusts_10m', 'N/A')} km/h",
                    "cloud_cover": f"{current.get('cloud_cover', 'N/A')}%",
                    "precipitation": f"{current.get('precipitation', 'N/A')} mm",
                    "data_source": "Open-Meteo API (miễn phí, không cần API key)",
                }

                return json5.dumps(weather_info, ensure_ascii=False)
            else:
                return json5.dumps(
                    {
                        "error": f"Không thể lấy thông tin thời tiết cho {location}",
                        "status_code": weather_response.status_code,
                    },
                    ensure_ascii=False,
                )

        except requests.RequestException as e:
            return json5.dumps({"error": f"Lỗi kết nối API: {str(e)}", "location": location}, ensure_ascii=False)
        except Exception as e:
            return json5.dumps({"error": f"Lỗi xử lý: {str(e)}", "location": location}, ensure_ascii=False)


# Cấu hình LLM
llm_cfg = {
    "model": "rain:4b",
    # 'model_server': 'https://6qnhia6pbsuze1-11434.proxy.runpod.net/v1',
    "model_server": "http://127.0.0.1:11434/v1",
    "api_key": "EMPTY",
    "generate_cfg": {
        "top_p": 0.8,
        "temperature": 0.7,
        # "extra_body": {
        #     "chat_template_kwargs": {"enable_thinking": False}  # default to True
        # },
    },
}

# Tạo Assistant với tools
bot = Assistant(
    llm=llm_cfg,
    system_message="""Bạn là một trợ lý AI thông minh. Bạn có thể:
    - Trả lời câu hỏi thông thường
    - Thực thi code Python khi cần thiết
    - Lấy thời gian hiện tại khi được yêu cầu
    - Lấy thông tin thời tiết hiện tại tại bất kỳ địa điểm nào trên thế giới
    
    Hãy sử dụng các công cụ phù hợp để trả lời câu hỏi của người dùng.""",
    function_list=["get_current_time", "get_current_weather"],
)

# Chat loop
messages = []
print("🤖 Chat với AI + Tools (gõ 'exit' để thoát)")
print("💡 Bạn có thể hỏi thời gian, thời tiết, yêu cầu tính toán, hoặc chat thông thường")
print("🌤️  Ví dụ: 'Thời tiết ở Hà Nội hôm nay thế nào?'")
print("🆓 Sử dụng Open-Meteo API - hoàn toàn miễn phí, không cần API key!")
print("-" * 70)

while True:
    user_input = input("\n👤 Bạn: ")

    if user_input.lower() in ["exit", "quit", "bye"]:
        print("👋 Tạm biệt!")
        break

    messages.append({"role": "user", "content": user_input})

    print("\n🤖 AI: ", end="")
    response_text = ""

    try:
        for response in bot.run(messages=messages):
            response_text = typewriter_print(response, response_text)

        messages.extend(response)

    except Exception as e:
        print(f"❌ Lỗi: {e}")
