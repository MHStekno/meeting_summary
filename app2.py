import os
import tempfile
import logging
import hashlib
from datetime import datetime
from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
import moviepy.editor as mp
from pydub import AudioSegment
from pydub.utils import make_chunks
from openai import OpenAI
from dotenv import load_dotenv
import math
import json
import time

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Configuration
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024 * 1024  # 5GB max file size
app.config['UPLOAD_FOLDER'] = tempfile.gettempdir()
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'webm', 'flv'}
CHUNK_LENGTH_MS = 10 * 60 * 1000  # 10 minutes per chunk for transcription

# Transcription cache directory
TRANSCRIPTIONS_DIR = os.path.join(os.getcwd(), 'transcriptions_cache')
os.makedirs(TRANSCRIPTIONS_DIR, exist_ok=True)
logger.info(f"Transcriptions cache directory: {TRANSCRIPTIONS_DIR}")

# Initialize OpenAI client with extended timeout
client = OpenAI(
    api_key=os.getenv('OPENAI_API_KEY'),
    timeout=300.0,  # 5 minutes timeout
    max_retries=3  # Maximum 3 retries
)


def calculate_file_hash(filepath):
    """Calculate MD5 hash of a file for caching"""
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def get_cached_transcription(audio_hash):
    """Check if transcription exists in cache"""
    cache_file = os.path.join(TRANSCRIPTIONS_DIR, f"{audio_hash}.json")

    if os.path.exists(cache_file):
        try:
            with open(cache_file, 'r', encoding='utf-8') as f:
                cached_data = json.load(f)
            logger.info(f"✅ Found cached transcription: {cache_file}")
            logger.info(f"   Original file: {cached_data.get('original_filename', 'unknown')}")
            logger.info(f"   Created: {cached_data.get('created_at', 'unknown')}")
            logger.info(f"   Language: {cached_data.get('language', 'unknown')}")
            return cached_data
        except Exception as e:
            logger.error(f"Error reading cached transcription: {str(e)}")
            return None

    return None


def save_transcription_to_cache(audio_hash, transcript, language, original_filename):
    """Save transcription to cache"""
    cache_file = os.path.join(TRANSCRIPTIONS_DIR, f"{audio_hash}.json")

    cache_data = {
        'text': transcript,
        'language': language,
        'original_filename': original_filename,
        'audio_hash': audio_hash,
        'created_at': datetime.now().isoformat(),
        'transcript_length': len(transcript)
    }

    try:
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(cache_data, f, ensure_ascii=False, indent=2)
        logger.info(f"💾 Saved transcription to cache: {cache_file}")
    except Exception as e:
        logger.error(f"Error saving transcription to cache: {str(e)}")


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def extract_audio_from_video(video_path, audio_path):
    """Extract audio from video file and save as MP3"""
    try:
        logger.info(f"Extracting audio from {video_path}")
        video = mp.VideoFileClip(video_path)
        video.audio.write_audiofile(audio_path, logger=None)
        video.close()
        logger.info(f"Audio extracted successfully to {audio_path}")
    except Exception as e:
        logger.error(f"Error extracting audio: {str(e)}")
        raise


def split_audio_into_chunks(audio_path, chunk_length_ms=CHUNK_LENGTH_MS):
    """Split audio file into chunks for processing long recordings"""
    try:
        logger.info(f"Loading audio file: {audio_path}")
        audio = AudioSegment.from_file(audio_path)

        total_length_ms = len(audio)
        num_chunks = math.ceil(total_length_ms / chunk_length_ms)

        logger.info(f"Audio duration: {total_length_ms / 1000 / 60:.2f} minutes")
        logger.info(f"Splitting into {num_chunks} chunks")

        chunks = make_chunks(audio, chunk_length_ms)
        return chunks
    except Exception as e:
        logger.error(f"Error splitting audio: {str(e)}")
        raise


def transcribe_audio_chunk(chunk, chunk_index, temp_dir):
    """Transcribe a single audio chunk using OpenAI Whisper API"""
    try:
        chunk_path = os.path.join(temp_dir, f"chunk_{chunk_index}.mp3")
        chunk.export(chunk_path, format="mp3")

        logger.info(f"Transcribing chunk {chunk_index + 1} with Whisper")

        with open(chunk_path, "rb") as audio_file:
            transcript = client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                response_format="verbose_json"
            )

        os.remove(chunk_path)

        return {
            'text': transcript.text,
            'language': transcript.language
        }
    except Exception as e:
        logger.error(f"Error transcribing chunk {chunk_index}: {str(e)}")
        raise


def transcribe_audio(audio_path, original_filename):
    """Transcribe entire audio file with caching support"""
    try:
        # Calculate audio file hash
        logger.info("Calculating audio file hash for cache lookup...")
        audio_hash = calculate_file_hash(audio_path)
        logger.info(f"Audio hash: {audio_hash}")

        # Check cache first
        cached_transcription = get_cached_transcription(audio_hash)
        if cached_transcription:
            logger.info("🎉 Using cached transcription - skipping Whisper API call!")
            return {
                'text': cached_transcription['text'],
                'language': cached_transcription['language'],
                'from_cache': True
            }

        # No cache found - proceed with transcription
        logger.info("No cached transcription found - starting new transcription...")

        with tempfile.TemporaryDirectory() as temp_dir:
            chunks = split_audio_into_chunks(audio_path)
            full_transcript = []
            detected_language = None

            for i, chunk in enumerate(chunks):
                result = transcribe_audio_chunk(chunk, i, temp_dir)
                full_transcript.append(result['text'])

                if i == 0:
                    detected_language = result['language']

                logger.info(f"Completed chunk {i + 1}/{len(chunks)} (Language: {result['language']})")

            complete_transcript = "\n\n".join(full_transcript)
            logger.info(f"Transcription complete. Detected language: {detected_language}")

            # Save to cache
            save_transcription_to_cache(
                audio_hash=audio_hash,
                transcript=complete_transcript,
                language=detected_language,
                original_filename=original_filename
            )

            return {
                'text': complete_transcript,
                'language': detected_language,
                'from_cache': False
            }
    except Exception as e:
        logger.error(f"Error in transcription: {str(e)}")
        raise


def generate_summary_with_retry(transcript, language=None, max_retries=3):
    """
    Generate organized summary like the PDF example
    SUMMARIZED not DETAILED
    """
    for attempt in range(max_retries):
        try:
            logger.info(f"📝 Attempt {attempt + 1}/{max_retries} - Generating summary with GPT-5.2")
            logger.info(f"Transcript length: {len(transcript)} characters (~{len(transcript) // 4} tokens)")

            if attempt > 0:
                wait_time = 2 ** attempt
                logger.info(f"⏳ Waiting {wait_time} seconds before retry...")
                time.sleep(wait_time)

            system_prompt = """ 
            أنت موثق جلسات ومحاضر محترف.

مهمتك:
تحويل تفريغ الجلسة إلى وثيقة منظمة ومُلخّصة بنفس أسلوب محاضر البرامج التدريبية.

قواعد أساسية:
- لا تنسخ النص حرفيًا.
- استخرج جميع النقاط المهمة فقط.
- احذف التكرار والتفاصيل الثانوية.
- التزم بالوضوح والتنظيم.
- لا تضف أي معلومات غير موجودة في التفريغ.

أسلوب الإخراج المطلوب:
- عناوين واضحة.
- قوائم مرقمة.
- نقاط فرعية عند الحاجة.
- لغة عربية مباشرة ومهنية.
- لا فقرات طويلة.

الهيكل الإلزامي للإخراج:

عنوان الجلسة

محاور الجلسة:
- سرد جميع محاور الجلسة كما وردت (بنقاط مختصرة).

أقسام الجلسة:
- لكل محور:
  - فقرة تلخيصية قصيرة (3–6 جمل).
  - ذكر المفاهيم الأساسية إن وُجدت.
  - ذكر الأمثلة العملية إن وُجدت.
  - ذكر الأخطاء الشائعة وتصحيحها إن ذُكرت.
  - ذكر الخطوات التطبيقية إن وُجدت.

الأنشطة:
- سرد الأنشطة العملية المذكورة مع وصف مختصر لكل نشاط.

الأطر أو النماذج أو المعايير:
- عرضها في نقاط منظمة مع شرح مختصر لكل عنصر.

الأمثلة أو المشاريع العملية:
- ذكر كل مثال أو مشروع.
- توضيح فكرته والغرض منه باختصار.

أسئلة الجلسة وإجاباتها:
- عرض كل سؤال بصيغة واضحة.
- إجابة مختصرة مباشرة (1–3 جمل).

رحلة البرنامج أو المسارات (إن وُجدت):
- عرض المسارات أو المراحل بشكل منظم.

أنشطة وتكليفات الأسبوع:
- سرد التكليفات كما وردت بنقاط واضحة.

معجم المصطلحات:
- استخراج المصطلحات المهمة فقط.
- تعريف كل مصطلح في جملة واحدة.

مهم جدًا:
- حافظ على نفس ترتيب ظهور الأفكار في التفريغ.
- لا تُغيّر المعنى.
- الناتج يجب أن يبدو كمحضر جلسة تدريبي رسمي.

"""

            start_time = time.time()
            logger.info("🚀 Calling GPT-5.2 API...")

            response = client.chat.completions.create(
                model="gpt-5.2",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": f"""لخّص هذا التفريغ بأسلوب منظم ومختصر:

{transcript}

⚠️ تذكير:
التزم بأسلوب تقارير البرامج التدريبية الرسمية.
ابدأ التلخيص:"""
                    }
                ],
                max_completion_tokens=16000,  # يمكن تقليله إلى 8000 للملخصات
            )

            elapsed_time = time.time() - start_time

            # Diagnostics
            logger.info("═" * 60)
            logger.info("📊 RESPONSE DIAGNOSTICS:")
            logger.info("═" * 60)

            finish_reason = response.choices[0].finish_reason
            logger.info(f"Finish Reason: {finish_reason}")

            if hasattr(response, 'usage') and response.usage:
                logger.info(f"Input Tokens: {response.usage.prompt_tokens}")
                logger.info(f"Output Tokens: {response.usage.completion_tokens}")
                logger.info(f"Total Tokens: {response.usage.total_tokens}")

            summary_text = response.choices[0].message.content

            if summary_text is None:
                logger.error("❌ Response content is None!")
                summary_text = ""
            elif summary_text.strip() == "":
                logger.error("❌ Response content is empty!")
            else:
                logger.info(f"✅ Content length: {len(summary_text)} characters")
                logger.info(f"✅ First 200 chars: {summary_text[:200]}")

            logger.info("═" * 60)

            if len(summary_text.strip()) == 0:
                error_msg = f"Empty response from GPT-5.2. Finish reason: {finish_reason}"

                if finish_reason == "length":
                    error_msg += " - OUTPUT TRUNCATED! Need more tokens."
                elif finish_reason == "content_filter":
                    error_msg += " - Content filtered by safety system."

                logger.error(f"❌ {error_msg}")

                if attempt < max_retries - 1:
                    logger.warning(f"🔄 Will retry...")
                    continue
                else:
                    raise Exception(error_msg)

            logger.info(f"✅ GPT-5.2 responded in {elapsed_time:.2f} seconds")
            logger.info(f"📄 Summary generated: {len(summary_text)} characters")

            # Save
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            summary_filename = f"meeting_summary_{timestamp}_GPT5.2.txt"
            summary_filepath = os.path.join(app.config['UPLOAD_FOLDER'], summary_filename)

            with open(summary_filepath, 'w', encoding='utf-8') as f:
                f.write(summary_text)

            logger.info(f"💾 Summary saved to {summary_filepath}")

            return {
                'summary': summary_text,
                'summary_file': summary_filepath,
                'total_size': len(summary_text),
                'model_used': 'gpt-5.2',
                'generation_time': elapsed_time,
                'attempts': attempt + 1,
                'finish_reason': finish_reason,
                'tokens_used': {
                    'input': response.usage.prompt_tokens if hasattr(response, 'usage') else 0,
                    'output': response.usage.completion_tokens if hasattr(response, 'usage') else 0,
                    'total': response.usage.total_tokens if hasattr(response, 'usage') else 0
                }
            }

        except Exception as e:
            logger.error(f"❌ Attempt {attempt + 1} failed: {str(e)}")

            if attempt == max_retries - 1:
                logger.error(f"🚫 All {max_retries} attempts failed!")

                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                error_filename = f"error_report_{timestamp}.txt"
                error_filepath = os.path.join(app.config['UPLOAD_FOLDER'], error_filename)

                with open(error_filepath, 'w', encoding='utf-8') as f:
                    f.write(f"Error Report - {timestamp}\n")
                    f.write("=" * 60 + "\n\n")
                    f.write(f"Transcript Length: {len(transcript)} characters\n")
                    f.write(f"All {max_retries} attempts failed\n\n")
                    f.write(f"Last Error: {str(e)}\n\n")
                    f.write("=" * 60 + "\n")
                    f.write("Transcript Preview:\n")
                    f.write(transcript[:1000])

                raise Exception(f"Failed after {max_retries} attempts. Error report: {error_filepath}. Error: {str(e)}")

            logger.warning(f"🔄 Retrying... ({attempt + 2}/{max_retries})")

            
def save_transcript_to_file(transcript, output_dir=None):
    """Save transcript to a text file"""
    try:
        if output_dir is None:
            output_dir = app.config['UPLOAD_FOLDER']

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"meeting_transcript_{timestamp}.txt"
        filepath = os.path.join(output_dir, filename)

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(transcript)

        logger.info(f"Transcript saved to {filepath}")
        return filepath
    except Exception as e:
        logger.error(f"Error saving transcript: {str(e)}")
        raise


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    cached_count = len([f for f in os.listdir(TRANSCRIPTIONS_DIR) if f.endswith('.json')])

    return jsonify({
        'status': 'healthy',
        'message': 'Meeting documentation API is running',
        'transcription_model': 'whisper-1',
        'summary_model': 'gpt-5.2',
        'max_output_tokens': 16000,
        'timeout': '300 seconds',
        'max_retries': 3,
        'strategy': '1-shot comprehensive generation with retry logic',
        'transcription_cache': {
            'enabled': True,
            'directory': TRANSCRIPTIONS_DIR,
            'cached_files': cached_count
        }
    }), 200


@app.route('/cache/stats', methods=['GET'])
def cache_stats():
    """Get statistics about cached transcriptions"""
    try:
        cache_files = [f for f in os.listdir(TRANSCRIPTIONS_DIR) if f.endswith('.json')]

        stats = {
            'total_cached': len(cache_files),
            'cache_directory': TRANSCRIPTIONS_DIR,
            'cached_items': []
        }

        for cache_file in cache_files:
            cache_path = os.path.join(TRANSCRIPTIONS_DIR, cache_file)
            try:
                with open(cache_path, 'r', encoding='utf-8') as f:
                    cached_data = json.load(f)
                stats['cached_items'].append({
                    'hash': cached_data.get('audio_hash', 'unknown'),
                    'original_file': cached_data.get('original_filename', 'unknown'),
                    'language': cached_data.get('language', 'unknown'),
                    'created_at': cached_data.get('created_at', 'unknown'),
                    'length': cached_data.get('transcript_length', 0)
                })
            except:
                continue

        return jsonify(stats), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/cache/clear', methods=['POST'])
def clear_cache():
    """Clear all cached transcriptions"""
    try:
        cache_files = [f for f in os.listdir(TRANSCRIPTIONS_DIR) if f.endswith('.json')]
        deleted_count = 0

        for cache_file in cache_files:
            cache_path = os.path.join(TRANSCRIPTIONS_DIR, cache_file)
            try:
                os.remove(cache_path)
                deleted_count += 1
            except:
                continue

        return jsonify({
            'success': True,
            'message': f'Cleared {deleted_count} cached transcription(s)',
            'deleted_count': deleted_count
        }), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/process-meeting', methods=['POST'])
def process_meeting():
    """Main endpoint to process meeting video with improved error handling"""
    try:
        if 'video' not in request.files:
            return jsonify({'error': 'No video file provided'}), 400

        video_file = request.files['video']
        if video_file.filename == '':
            return jsonify({'error': 'No video file selected'}), 400

        if not allowed_file(video_file.filename):
            return jsonify({
                'error': f'Invalid file type. Allowed types: {", ".join(ALLOWED_EXTENSIONS)}'
            }), 400

        logger.info(f"Processing video: {video_file.filename}")

        filename = secure_filename(video_file.filename)
        video_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        video_file.save(video_path)

        try:
            # Extract audio
            audio_filename = f"{os.path.splitext(filename)[0]}.mp3"
            audio_path = os.path.join(app.config['UPLOAD_FOLDER'], audio_filename)
            extract_audio_from_video(video_path, audio_path)

            # Transcribe with caching
            logger.info("Starting transcription (with cache check)...")
            transcription_result = transcribe_audio(audio_path, filename)
            transcript = transcription_result['text']
            detected_language = transcription_result['language']
            from_cache = transcription_result.get('from_cache', False)

            logger.info(f"Transcription completed. Language: {detected_language}")
            logger.info(f"Transcript length: {len(transcript)} characters")
            logger.info(f"Source: {'CACHE' if from_cache else 'NEW (Whisper API)'}")

            # Generate documentation with retry
            logger.info("Starting documentation generation with GPT-5.2 (with retry logic)...")
            summary_result = generate_summary_with_retry(transcript, detected_language)

            # Save transcript copy
            transcript_path = save_transcript_to_file(transcript)

            summary_text = summary_result['summary']
            summary_file = summary_result['summary_file']
            total_size = summary_result['total_size']
            model_used = summary_result['model_used']
            generation_time = summary_result.get('generation_time', 0)
            attempts = summary_result.get('attempts', 1)

            # Clean up temporary files
            os.remove(video_path)
            os.remove(audio_path)

            logger.info("✅ Processing completed successfully!")
            logger.info(f"Final summary size: {total_size:,} characters")
            logger.info(f"Generation time: {generation_time:.2f} seconds")
            logger.info(f"Attempts needed: {attempts}")

            return jsonify({
                'success': True,
                'summary': summary_text[:5000] + "..." if len(summary_text) > 5000 else summary_text,
                'transcript': transcript[:2000] + "..." if len(transcript) > 2000 else transcript,
                'language': detected_language,
                'summary_file': summary_file,
                'transcript_file': transcript_path,
                'summary_length': total_size,
                'transcript_length': len(transcript),
                'model': model_used,
                'transcription_cached': from_cache,
                'generation_time_seconds': generation_time,
                'api_attempts': attempts,
                'message': f'Meeting processed successfully using {model_used}. Transcription from {"CACHE" if from_cache else "Whisper API"}. Generated {total_size:,} characters in {generation_time:.1f}s ({attempts} attempt{"s" if attempts > 1 else ""}).'
            }), 200

        except Exception as e:
            if os.path.exists(video_path):
                os.remove(video_path)
            if 'audio_path' in locals() and os.path.exists(audio_path):
                os.remove(audio_path)
            raise

    except Exception as e:
        logger.error(f"Error processing meeting: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


if __name__ == '__main__':
    if not os.getenv('OPENAI_API_KEY'):
        logger.error("OPENAI_API_KEY not found in environment variables")
        exit(1)

    logger.info("=" * 60)
    logger.info("Meeting Documentation API Starting...")
    logger.info("Transcription: Whisper-1 (with caching)")
    logger.info(f"Cache Directory: {TRANSCRIPTIONS_DIR}")
    logger.info("Documentation: GPT-5.2")
    logger.info("Max Output Tokens: 16000")
    logger.info("Timeout: 300 seconds")
    logger.info("Max Retries: 3 with exponential backoff")
    logger.info("=" * 60)

    app.run(debug=True, host='0.0.0.0', port=5000)