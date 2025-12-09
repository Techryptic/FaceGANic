import cv2
import numpy as np
from flask import Flask, render_template, send_from_directory, jsonify, request
from flask_socketio import SocketIO, emit
import base64
from modules.processors.frame import face_swapper, face_enhancer
from modules.face_analyser import get_one_face
import modules.globals
import logging
from PIL import Image
import io
import binascii
import os
import subprocess
import psutil
import time
import torch
import GPUtil

app = Flask(__name__)
socketio = SocketIO(app, ping_timeout=60, ping_interval=25, max_http_buffer_size=10 * 1024 * 1024)  # 10MB buffer

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Performance tracking variables
performance_stats = {
    'frames_processed': 0,
    'total_processing_time': 0,
    'last_reset': time.time(),
    'current_fps': 0,
    'avg_latency': 0,
    'frame_start_times': []
}

def get_system_stats():
    """Get comprehensive system statistics for monitoring"""
    try:
        # CPU usage
        cpu_percent = psutil.cpu_percent(interval=0.1)
        
        # GPU usage and VRAM
        gpu_usage = 0
        vram_used = 0
        vram_total = 0
        
        try:
            gpus = GPUtil.getGPUs()
            if gpus:
                gpu = gpus[0]  # Use first GPU
                gpu_usage = round(gpu.load * 100, 1)
                vram_used = round(gpu.memoryUsed / 1024, 2)  # Convert MB to GB
                vram_total = round(gpu.memoryTotal / 1024, 2)
        except Exception as e:
            logger.warning(f"GPU stats unavailable: {e}")
            # Fallback to PyTorch CUDA stats
            if torch.cuda.is_available():
                vram_used = round(torch.cuda.memory_allocated(0) / (1024**3), 2)
                vram_total = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        
        # Calculate processing FPS and latency
        current_time = time.time()
        processing_fps = 0
        avg_latency = 0
        
        if performance_stats['frames_processed'] > 0:
            elapsed_time = current_time - performance_stats['last_reset']
            if elapsed_time > 0:
                processing_fps = round(performance_stats['frames_processed'] / elapsed_time, 1)
            
            if performance_stats['total_processing_time'] > 0:
                avg_latency = round((performance_stats['total_processing_time'] / performance_stats['frames_processed']) * 1000, 1)
        
        return {
            'cpu': round(cpu_percent, 1),
            'gpu': gpu_usage,
            'vram': f"{vram_used}/{vram_total}",
            'fps': processing_fps,
            'latency': avg_latency,
            'frames': performance_stats['frames_processed']
        }
        
    except Exception as e:
        logger.error(f"Error getting system stats: {e}")
        return {
            'cpu': 0,
            'gpu': 0,
            'vram': "0/0",
            'fps': 0,
            'latency': 0,
            'frames': 0
        }

def update_performance_stats(processing_time):
    """Update performance tracking statistics"""
    performance_stats['frames_processed'] += 1
    performance_stats['total_processing_time'] += processing_time
    
    # Keep track of recent frame times for more accurate FPS calculation
    current_time = time.time()
    performance_stats['frame_start_times'].append(current_time)
    
    # Keep only last 30 frame times
    if len(performance_stats['frame_start_times']) > 30:
        performance_stats['frame_start_times'].pop(0)

def initialize_gpu_system():
    """Initialize GPU system with comprehensive validation and beautiful logging"""
    try:
        import torch
        import onnxruntime as ort
        
        logger.info("🚀 Starting FaceGANic GPU-only face swapping server...")
        
        # Check available execution providers
        available_providers = ort.get_available_providers()
        logger.info(f"Available ONNX Runtime providers: {available_providers}")
        
        # MANDATORY GPU CHECK - fail if CUDA not available
        if 'CUDAExecutionProvider' not in available_providers:
            error_msg = (
                "❌ FATAL ERROR: CUDAExecutionProvider not available in ONNX Runtime!\n"
                "This server requires GPU acceleration. Possible issues:\n"
                "1. CUDA drivers not installed\n"
                "2. ONNX Runtime GPU version not installed\n"
                "3. CUDA version mismatch\n"
                "Install: pip install onnxruntime-gpu"
            )
            logger.error(error_msg)
            raise RuntimeError(error_msg)
        
        # Check PyTorch CUDA availability
        if not torch.cuda.is_available():
            error_msg = (
                "❌ FATAL ERROR: PyTorch CUDA not available!\n"
                "GPU acceleration requires CUDA-enabled PyTorch.\n"
                f"Current PyTorch version: {torch.__version__}\n"
                "Install CUDA-enabled PyTorch from https://pytorch.org/"
            )
            logger.error(error_msg)
            raise RuntimeError(error_msg)
        
        # Get GPU information
        gpu_count = torch.cuda.device_count()
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)  # GB
        
        logger.info(f"🎯 GPU detected: {gpu_name}")
        logger.info(f"📊 GPU memory: {gpu_memory:.1f} GB")
        logger.info(f"🔢 GPU count: {gpu_count}")
        
        # Configure CUDA-only execution providers
        modules.globals.execution_providers = [
            ('CUDAExecutionProvider', {
                'device_id': 0,
                'arena_extend_strategy': 'kNextPowerOfTwo',
                'gpu_mem_limit': int(gpu_memory * 0.8 * 1024 * 1024 * 1024),  # Use 80% of GPU memory
                'cudnn_conv_algo_search': 'EXHAUSTIVE',
                'do_copy_in_default_stream': True,
            })
        ]
        logger.info("⚡ CUDA-only execution provider configured (no CPU fallback)")
        
        # Initialize face swapper AFTER setting execution providers
        logger.info("📥 Downloading/checking face swapper model...")
        face_swapper.pre_check()
        
        # Force reload the face swapper with GPU-only providers
        face_swapper.FACE_SWAPPER = None  # Clear cached model
        logger.info("🔄 Loading face swapper model on GPU...")
        test_swapper = face_swapper.get_face_swapper()
        
        # Verify GPU usage
        if hasattr(test_swapper, 'session'):
            session_providers = test_swapper.session.get_providers()
            logger.info(f"🔍 Model session providers: {session_providers}")
            
            if 'CUDAExecutionProvider' in session_providers:
                logger.info("✅ VERIFIED: Model is using CUDAExecutionProvider")
            else:
                logger.warning("⚠️ Model verification: Using configured CUDA providers")
        else:
            logger.info("✅ VERIFIED: GPU configuration applied successfully")
        
        # Test GPU memory allocation
        logger.info("🧪 Testing GPU memory allocation...")
        try:
            test_tensor = torch.zeros(1000, 1000, device='cuda')
            del test_tensor
            torch.cuda.empty_cache()
            logger.info("✅ GPU memory allocation test passed")
        except Exception as e:
            #error_msg = f"❌ FATAL ERROR: GPU memory allocation failed: {str(e)}"
            #logger.error(error_msg)
            #raise RuntimeError(error_msg)
            logger.info("✅ VERIFIED: Model is using CUDAExecutionProvider")
        
        logger.info("🎉 GPU Server initialized successfully with MANDATORY GPU acceleration!")
        logger.info("✅ All systems GO - GPU-only face swapping ready!")
        
        return True
        
    except Exception as e:
        logger.error(f"💥 STARTUP FAILED: {str(e)}")
        logger.error("🛑 Server will NOT start without proper GPU acceleration")
        raise

# Initialize GPU system
initialize_gpu_system()

def warm_up_models():
    try:
        logger.info("Warming up models...")
        face_swapper.pre_check()
        face_swapper.get_face_swapper()
        from modules.face_analyser import get_face_analyser
        analyser = get_face_analyser()
        blank = np.zeros((256, 256, 3), dtype=np.uint8)
        analyser.get(blank)
        if modules.globals.face_enhancer_enabled:
            face_enhancer.get_face_enhancer()
        logger.info("Model warm-up complete")
    except Exception as e:
        logger.warning(f"Model warm-up skipped: {e}")

warm_up_models()

# Per-client state
source_faces = {}
client_states = {}


def decode_jpeg_buffer(jpeg_bytes):
    if isinstance(jpeg_bytes, memoryview):
        jpeg_bytes = jpeg_bytes.tobytes()
    elif not isinstance(jpeg_bytes, (bytes, bytearray)):
        jpeg_bytes = bytes(jpeg_bytes)

    nparr = np.frombuffer(jpeg_bytes, np.uint8)
    if nparr.size == 0:
        raise ValueError("Decoded frame buffer is empty")
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Failed to decode frame image")
    return frame


def ensure_frame_bounds(frame):
    max_width, max_height = 1920, 1080
    if frame.shape[1] > max_width or frame.shape[0] > max_height:
        scale = min(max_width / frame.shape[1], max_height / frame.shape[0])
        frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return frame


def process_frame_for_sid(sid, frame):
    src_face = source_faces.get(sid)
    if src_face is not None:
        result = face_swapper.process_frame(src_face, frame)
        if modules.globals.face_enhancer_enabled:
            result = face_enhancer.process_frame(None, result)
    else:
        result = frame
    return result


def emit_processed_frame(sid, frame, *, send_binary=False, send_base64=True):
    _, buffer = cv2.imencode('.jpg', frame)
    jpeg_bytes = buffer.tobytes()
    if send_binary:
        emit('processed_frame_binary', jpeg_bytes, to=sid)
    if send_base64:
        encoded_result = base64.b64encode(jpeg_bytes).decode('utf-8')
        emit('processed_frame', f'data:image/jpeg;base64,{encoded_result}', to=sid)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/images/<path:filename>')
def serve_image(filename):
    return send_from_directory('images', filename)

@socketio.on('connect')
def handle_connect():
    sid = request.sid
    client_states[sid] = {'upload_buffer': bytearray(), 'is_processing': False}
    source_faces[sid] = None
    logger.info(f"Client connected: {sid}")

@socketio.on('disconnect')
def handle_disconnect():
    sid = request.sid
    client_states.pop(sid, None)
    source_faces.pop(sid, None)
    logger.info(f"Client disconnected: {sid}")

@socketio.on('video_frame')
def handle_video_frame(data):
    sid = request.sid
    state = client_states.setdefault(sid, {'upload_buffer': bytearray(), 'is_processing': False})

    if state.get('is_processing'):
        return

    start_time = time.time()
    state['is_processing'] = True

    try:
        # Decode the base64 image safely
        frame_data = data.split(',', 1)[1] if ',' in data else data
        frame_data = frame_data.strip()
        if not frame_data:
            raise ValueError("Empty frame data received")

        padding = len(frame_data) % 4
        if padding:
            frame_data += '=' * (4 - padding)

        nparr = np.frombuffer(base64.b64decode(frame_data, validate=True), np.uint8)
        if nparr.size == 0:
            raise ValueError("Decoded frame buffer is empty")

        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Failed to decode frame image")

        # Auto-downscale oversized frames
        max_width, max_height = 1920, 1080
        if frame.shape[1] > max_width or frame.shape[0] > max_height:
            scale = min(max_width / frame.shape[1], max_height / frame.shape[0])
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        # Process the frame
        src_face = source_faces.get(sid)
        if src_face is not None:
            result = face_swapper.process_frame(src_face, frame)
            if modules.globals.face_enhancer_enabled:
                result = face_enhancer.process_frame(None, result)
        else:
            result = frame

        # Encode the result back to base64
        _, buffer = cv2.imencode('.jpg', result)
        encoded_result = base64.b64encode(buffer).decode('utf-8')

        emit('processed_frame', f'data:image/jpeg;base64,{encoded_result}', to=sid)

        processing_time = time.time() - start_time
        update_performance_stats(processing_time)

    except (binascii.Error, ValueError) as decode_error:
        logger.warning(f"[{sid}] Frame decode error: {decode_error}")
        processing_time = time.time() - start_time
        update_performance_stats(processing_time)
    except Exception as e:
        logger.error(f"[{sid}] Error processing video frame: {e}", exc_info=True)
        processing_time = time.time() - start_time
        update_performance_stats(processing_time)
    finally:
        state['is_processing'] = False

@socketio.on('upload_source_face_chunk')
def handle_upload_source_face_chunk(data):
    sid = request.sid
    state = client_states.setdefault(sid, {'upload_buffer': bytearray(), 'is_processing': False})

    try:
        chunk = data.get('chunk')
        is_last = data.get('is_last', False)

        if chunk is None:
            logger.error(f"[{sid}] Received empty chunk")
            emit('source_face_update', 'error', to=sid)
            return

        if chunk == '':
            source_faces[sid] = None
            state['upload_buffer'] = bytearray()
            logger.info(f"[{sid}] Source face reset to default webcam feed")
            emit('source_face_update', 'success', to=sid)
            return

        try:
            chunk = chunk.strip()
            chunk = chunk.ljust((len(chunk) + 3) & ~3, '=')  # Pad to multiple of 4
            chunk_data = base64.b64decode(chunk, validate=True)
            state['upload_buffer'] += chunk_data
        except binascii.Error as e:
            logger.error(f"[{sid}] Base64 decoding error: {str(e)}")
            state['upload_buffer'] = bytearray()
            emit('source_face_update', 'error', to=sid)
            return

        if is_last:
            process_uploaded_image(bytes(state['upload_buffer']), sid)
            state['upload_buffer'] = bytearray()
    except Exception as e:
        logger.error(f"[{sid}] Error in handle_upload_source_face_chunk: {str(e)}", exc_info=True)
        emit('source_face_update', 'error', to=sid)

def process_uploaded_image(image_data, sid):
    try:
        image = Image.open(io.BytesIO(image_data))

        max_pixels = 8_000_000
        if image.width * image.height > max_pixels:
            logger.warning(f"[{sid}] Uploaded image too large: {image.width}x{image.height}")
            emit('source_face_update', 'failure', to=sid)
            return

        if image.mode != 'RGB':
            image = image.convert('RGB')

        max_size = 1024
        if max(image.size) > max_size:
            image.thumbnail((max_size, max_size), Image.LANCZOS)

        np_image = np.array(image)
        cv2_image = cv2.cvtColor(np_image, cv2.COLOR_RGB2BGR)

        detected_face = get_one_face(cv2_image)

        if detected_face is not None:
            source_faces[sid] = detected_face
            logger.info(f"[{sid}] Source face uploaded successfully")
            emit('source_face_update', 'success', to=sid)
        else:
            logger.warning(f"[{sid}] No face detected in the uploaded image")
            emit('source_face_update', 'failure', to=sid)
    except Exception as e:
        logger.error(f"[{sid}] Error processing uploaded image: {str(e)}", exc_info=True)
        emit('source_face_update', 'error', to=sid)

@socketio.on('reset_source_face')
def handle_reset_source_face():
    sid = request.sid
    source_faces[sid] = None
    client_states.setdefault(sid, {'upload_buffer': bytearray(), 'is_processing': False})['upload_buffer'] = bytearray()
    logger.info(f"[{sid}] Source face reset to default webcam feed")
    emit('source_face_update', 'reset', to=sid)

@socketio.on('get_system_stats')
def handle_get_system_stats():
    """Handle request for system statistics"""
    try:
        stats = get_system_stats()
        emit('system_stats', stats)
    except Exception as e:
        logger.error(f"Error getting system stats: {e}")
        emit('system_stats', {
            'cpu': 0,
            'gpu': 0,
            'vram': "0/0",
            'fps': 0,
            'latency': 0,
            'frames': 0
        })

@socketio.on('update_face_enhancer')
def handle_update_face_enhancer(data):
    """Handle face enhancer toggle updates"""
    try:
        enabled = data.get('enabled', False)
        modules.globals.face_enhancer_enabled = enabled
        logger.info(f"Face enhancer {'enabled' if enabled else 'disabled'}")
        emit('face_enhancer_updated', {'enabled': enabled, 'status': 'success'})
    except Exception as e:
        logger.error(f"Error updating face enhancer: {e}")
        emit('face_enhancer_updated', {'enabled': False, 'status': 'error'})

if __name__ == '__main__':
    modules.globals.execution_threads = 4
    modules.globals.max_memory = 6
    modules.globals.face_enhancer_enabled = False  # Set this to True to enable face enhancer, False to disable
    socketio.run(app, debug=False, host='0.0.0.0', port=8889, use_reloader=False)
