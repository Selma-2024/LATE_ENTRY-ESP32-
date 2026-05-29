"""
Email Notification Module for Late Entry Detection System
Sends email alerts to HOD with captured photo of late arrivals

Features:
- Retry logic with exponential backoff
- Config validation before send
- Environment variable fallback for credentials
- Inline image embedding in HTML
- Daily rate limiting per person
- Structured logging to file
"""

import smtplib
import json
import os
import logging
import time as _time
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.image import MIMEImage
from datetime import datetime, date
from collections import defaultdict

# ─── Logging Setup ───────────────────────────────────────────────
LOG_DIR = os.path.join(os.path.dirname(__file__), 'logs')
os.makedirs(LOG_DIR, exist_ok=True)

logger = logging.getLogger('email_notifier')
logger.setLevel(logging.DEBUG)

# File handler — persistent log
_fh = logging.FileHandler(os.path.join(LOG_DIR, 'email.log'), encoding='utf-8')
_fh.setFormatter(logging.Formatter('%(asctime)s | %(levelname)-7s | %(message)s'))
logger.addHandler(_fh)

# Console handler — mirrors to stdout
_ch = logging.StreamHandler()
_ch.setFormatter(logging.Formatter('[%(levelname)s] %(message)s'))
logger.addHandler(_ch)


# ─── Config Cache ────────────────────────────────────────────────
_config_cache = None
_config_mtime = 0


def load_config():
    """Load email configuration from config.json with file-level caching."""
    global _config_cache, _config_mtime
    config_path = os.path.join(os.path.dirname(__file__), 'config.json')
    current_mtime = os.path.getmtime(config_path)

    if _config_cache is None or current_mtime != _config_mtime:
        with open(config_path, 'r') as f:
            _config_cache = json.load(f)
        _config_mtime = current_mtime
        logger.debug("Config loaded/refreshed from disk")

    return _config_cache


def _validate_email_config(email_config):
    """Validate that all required email fields are present and non-empty."""
    required = ['sender_email', 'smtp_server', 'smtp_port', 'hod_email']
    missing = [k for k in required if not email_config.get(k)]
    if missing:
        logger.error(f"Missing email config fields: {', '.join(missing)}")
        return False

    # Password: prefer env var, fall back to config
    password = os.environ.get('LATE_ENTRY_EMAIL_PASSWORD', email_config.get('sender_password', ''))
    if not password:
        logger.error("No sender_password in config.json and LATE_ENTRY_EMAIL_PASSWORD env var not set")
        return False

    return True


def _get_sender_password(email_config):
    """Return password from env var (preferred) or config file."""
    return os.environ.get('LATE_ENTRY_EMAIL_PASSWORD', email_config.get('sender_password', ''))


# ─── Daily Rate Limiter ──────────────────────────────────────────
_daily_send_counts = defaultdict(int)   # key: "person_name_YYYYMMDD"
_last_reset_date = date.today()


def _check_rate_limit(person_name, max_per_day=5):
    """Return True if this person can still receive emails today."""
    global _daily_send_counts, _last_reset_date

    today = date.today()
    if today != _last_reset_date:
        _daily_send_counts.clear()
        _last_reset_date = today

    key = f"{person_name}_{today.isoformat()}"
    if _daily_send_counts[key] >= max_per_day:
        logger.warning(f"Rate limit reached for {person_name} ({max_per_day}/day)")
        return False

    _daily_send_counts[key] += 1
    return True


# ─── Main Send Function ──────────────────────────────────────────

def send_late_entry_notification(person_name, photo_path, entry_time, class_hour):
    """
    Send email notification to HOD about late entry.

    Args:
        person_name: Name of the person who entered late
        photo_path: Path to the captured photo
        entry_time: Time of entry (datetime object or string)
        class_hour: Name of the class hour (e.g., "First Hour")

    Returns:
        bool: True if email sent successfully, False otherwise
    """
    config = load_config()
    email_config = config['email']

    # ── Validate config ──
    if not _validate_email_config(email_config):
        return False

    # ── Rate limit check ──
    max_daily = email_config.get('max_daily_emails_per_person', 5)
    if not _check_rate_limit(person_name, max_daily):
        return False

    # ── Build message ──
    msg = MIMEMultipart('related')  # 'related' for inline images
    msg['From'] = email_config['sender_email']
    msg['To'] = email_config['hod_email']
    msg['Subject'] = f"Late Entry Alert: {person_name} - {class_hour}"

    # Format time
    if isinstance(entry_time, datetime):
        time_str = entry_time.strftime("%I:%M:%S %p")
        date_str = entry_time.strftime("%B %d, %Y")
    else:
        time_str = str(entry_time)
        date_str = datetime.now().strftime("%B %d, %Y")

    # Decide whether to embed inline image
    has_photo = photo_path and os.path.exists(photo_path)
    photo_section = ""
    if has_photo:
        photo_section = """
        <div style="margin-top: 15px; text-align: center;">
            <img src="cid:late_entry_photo" style="max-width: 400px; border-radius: 8px;
                 border: 2px solid #ddd;" alt="Late entry capture"/>
        </div>
        """

    html_body = f"""
    <html>
    <body style="font-family: Arial, sans-serif; padding: 20px;">
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    padding: 20px; border-radius: 10px; color: white; margin-bottom: 20px;">
            <h1 style="margin: 0;">Late Entry Detection Alert</h1>
        </div>

        <div style="background: #f8f9fa; padding: 20px; border-radius: 10px; margin-bottom: 20px;">
            <h2 style="color: #333; margin-top: 0;">Student Details</h2>
            <table style="width: 100%; border-collapse: collapse;">
                <tr>
                    <td style="padding: 10px; border-bottom: 1px solid #ddd; font-weight: bold;">Name:</td>
                    <td style="padding: 10px; border-bottom: 1px solid #ddd; color: #e74c3c; font-size: 18px;">
                        <strong>{person_name}</strong>
                    </td>
                </tr>
                <tr>
                    <td style="padding: 10px; border-bottom: 1px solid #ddd; font-weight: bold;">Entry Time:</td>
                    <td style="padding: 10px; border-bottom: 1px solid #ddd;">{time_str}</td>
                </tr>
                <tr>
                    <td style="padding: 10px; border-bottom: 1px solid #ddd; font-weight: bold;">Date:</td>
                    <td style="padding: 10px; border-bottom: 1px solid #ddd;">{date_str}</td>
                </tr>
                <tr>
                    <td style="padding: 10px; border-bottom: 1px solid #ddd; font-weight: bold;">Class Period:</td>
                    <td style="padding: 10px; border-bottom: 1px solid #ddd;">{class_hour}</td>
                </tr>
            </table>
        </div>

        {photo_section}

        <div style="background: #fff3cd; padding: 15px; border-radius: 10px; border-left: 4px solid #ffc107; margin-top: 15px;">
            <p style="margin: 0; color: #856404;">
                <strong>Photo Evidence:</strong> A captured image of the late entry is {'embedded above and ' if has_photo else ''}attached to this email.
            </p>
        </div>

        <hr style="border: none; border-top: 1px solid #eee; margin: 20px 0;">

        <p style="color: #666; font-size: 12px;">
            This is an automated message from the Late Entry Detection System.<br>
            Generated by AI-based Face Recognition System.
        </p>
    </body>
    </html>
    """

    msg.attach(MIMEText(html_body, 'html'))

    # Attach photo (both inline and as downloadable attachment)
    if has_photo:
        with open(photo_path, 'rb') as f:
            img_data = f.read()

        # Inline image (referenced by cid in HTML)
        inline_img = MIMEImage(img_data)
        inline_img.add_header('Content-ID', '<late_entry_photo>')
        inline_img.add_header('Content-Disposition', 'inline')
        msg.attach(inline_img)

        # Downloadable attachment
        attach_img = MIMEImage(img_data, name=os.path.basename(photo_path))
        attach_img.add_header(
            'Content-Disposition', 'attachment',
            filename=f"late_entry_{person_name}_{datetime.now().strftime('%H%M%S')}.jpg"
        )
        msg.attach(attach_img)

    # ── Send with retry ──
    retry_attempts = email_config.get('retry_attempts', 3)
    password = _get_sender_password(email_config)

    for attempt in range(1, retry_attempts + 1):
        try:
            with smtplib.SMTP(email_config['smtp_server'], email_config['smtp_port'], timeout=15) as server:
                server.starttls()
                server.login(email_config['sender_email'], password)
                server.send_message(msg)

            logger.info(f"Email sent to {email_config['hod_email']} for {person_name} (attempt {attempt})")
            return True

        except smtplib.SMTPAuthenticationError:
            logger.error("SMTP authentication failed — check sender_email/password in config.json")
            logger.error("For Gmail, use an App Password: https://myaccount.google.com/apppasswords")
            return False  # Don't retry auth errors

        except Exception as e:
            logger.warning(f"Send attempt {attempt}/{retry_attempts} failed: {e}")
            if attempt < retry_attempts:
                backoff = 2 ** attempt  # 2s, 4s, 8s
                logger.info(f"Retrying in {backoff}s...")
                _time.sleep(backoff)

    logger.error(f"All {retry_attempts} send attempts failed for {person_name}")
    return False


# ─── Connection Test ──────────────────────────────────────────────

def test_email_connection():
    """Test if email configuration is working."""
    config = load_config()
    email_config = config['email']

    logger.info("--- Email Configuration Test ---")
    logger.info(f"Sender:      {email_config['sender_email']}")
    logger.info(f"HOD Email:   {email_config['hod_email']}")
    logger.info(f"SMTP Server: {email_config['smtp_server']}:{email_config['smtp_port']}")

    if not _validate_email_config(email_config):
        return False

    password = _get_sender_password(email_config)

    try:
        with smtplib.SMTP(email_config['smtp_server'], email_config['smtp_port'], timeout=10) as server:
            server.starttls()
            server.login(email_config['sender_email'], password)

        logger.info("Email connection test PASSED ✓")
        return True

    except smtplib.SMTPAuthenticationError:
        logger.error("Authentication failed!")
        logger.error("For Gmail, create an App Password: https://myaccount.google.com/apppasswords")
        return False

    except Exception as e:
        logger.error(f"Connection test failed: {e}")
        return False


if __name__ == "__main__":
    print("Testing email configuration...")
    test_email_connection()