import 'package:flutter/material.dart';
import 'package:flutter/foundation.dart';
import 'package:camera/camera.dart';
import 'package:math_expressions/math_expressions.dart';
import 'package:flutter_tts/flutter_tts.dart';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'package:permission_handler/permission_handler.dart';
import 'dart:async';
import 'dart:math' as math;
import 'dart:io';
import 'dart:typed_data';

void main() async {
  WidgetsFlutterBinding.ensureInitialized();
  
  // Request permissions first
  await Permission.camera.request();
  
  // Initialize cameras
  final cameras = await availableCameras();
  
  runApp(GenderCalcApp(cameras: cameras));
}

class GenderCalcApp extends StatelessWidget {
  final List<CameraDescription> cameras;
  
  const GenderCalcApp({super.key, required this.cameras});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'GenderCalc',
      theme: ThemeData(
        primarySwatch: Colors.blue,
        fontFamily: 'Roboto',
      ),
      home: CalculatorScreen(cameras: cameras),
      debugShowCheckedModeBanner: false,
    );
  }
}

// Enhanced Gender Detection Service using Google ML Kit
class GenderDetectionService {
  static final FaceDetector _faceDetector = FaceDetector(
    options: FaceDetectorOptions(
      enableClassification: false, // We'll do our own classification
      enableLandmarks: true,
      enableContours: false,
      enableTracking: false,
      minFaceSize: 0.15, // Increased for better detection
      performanceMode: FaceDetectorMode.accurate,
    ),
  );
  
  static Future<Map<String, dynamic>> detectGender(String imagePath) async {
    try {
      final inputImage = InputImage.fromFilePath(imagePath);
      final faces = await _faceDetector.processImage(inputImage);
      
      print('Detected ${faces.length} faces from file'); // Debug log
      
      if (faces.isEmpty) {
        return {
          'faceDetected': false,
          'gender': 'no_face',
          'confidence': 0.0,
          'faceCount': 0,
        };
      }
      
      // Get the largest face (closest to camera)
      Face largestFace = faces.first;
      double maxArea = 0;
      
      for (Face face in faces) {
        double area = face.boundingBox.width * face.boundingBox.height;
        if (area > maxArea) {
          maxArea = area;
          largestFace = face;
        }
      }
      
      // Enhanced gender detection using multiple face features
      String detectedGender = _classifyGender(largestFace);
      double confidence = _calculateConfidence(largestFace);
      
      print('Gender: $detectedGender, Confidence: $confidence'); // Debug log
      
      return {
        'faceDetected': true,
        'gender': detectedGender,
        'confidence': confidence,
        'faceCount': faces.length,
        'boundingBox': largestFace.boundingBox,
      };
      
    } catch (e) {
      print('Gender detection error: $e');
      return {
        'faceDetected': false,
        'gender': 'no_face',
        'confidence': 0.0,
        'faceCount': 0,
      };
    }
  }
  
  // Enhanced gender classification using face landmarks and features
  static String _classifyGender(Face face) {
    // Get face landmarks
    final landmarks = face.landmarks;
    final boundingBox = face.boundingBox;
    
    int maleScore = 0;
    int femaleScore = 0;
    
    // Feature 1: Face width-to-height ratio
    double faceRatio = boundingBox.width / boundingBox.height;
    if (faceRatio > 0.85) maleScore++; // Wider faces tend to be male
    else femaleScore++; // Narrower faces tend to be female
    
    // Feature 2: Jaw width (using face contours if available)
    if (boundingBox.width > 120) maleScore++; // Wider jaw
    else femaleScore++; // Narrower jaw
    
    // Feature 3: Eye positioning and size
    final leftEye = landmarks[FaceLandmarkType.leftEye];
    final rightEye = landmarks[FaceLandmarkType.rightEye];
    
    if (leftEye != null && rightEye != null) {
      // Fixed: Convert to double explicitly
      double eyeDistance = (rightEye.position.x - leftEye.position.x).abs().toDouble();
      double eyeToFaceRatio = eyeDistance / boundingBox.width;
      
      if (eyeToFaceRatio < 0.4) maleScore++; // Smaller eyes relative to face
      else femaleScore++; // Larger eyes relative to face
    }
    
    // Feature 4: Nose characteristics
    final noseBase = landmarks[FaceLandmarkType.noseBase];
    if (noseBase != null) {
      double noseToFaceRatio = noseBase.position.y / boundingBox.height;
      if (noseToFaceRatio > 0.6) maleScore++; // Lower nose position
      else femaleScore++; // Higher nose position
    }
    
    // Feature 5: Mouth characteristics
    final leftMouth = landmarks[FaceLandmarkType.leftMouth];
    final rightMouth = landmarks[FaceLandmarkType.rightMouth];
    
    if (leftMouth != null && rightMouth != null) {
      // Fixed: Convert to double explicitly
      double mouthWidth = (rightMouth.position.x - leftMouth.position.x).abs().toDouble();
      double mouthToFaceRatio = mouthWidth / boundingBox.width;
      
      if (mouthToFaceRatio < 0.25) femaleScore++; // Smaller mouth
      else maleScore++; // Larger mouth
    }
    
    // Feature 6: Cheek prominence (using face height and width)
    if (boundingBox.height > boundingBox.width * 1.3) femaleScore++; // Longer face
    else maleScore++; // Broader face
    
    // Feature 7: Face area classification
    double faceArea = boundingBox.width * boundingBox.height;
    if (faceArea > 20000) maleScore++; // Larger faces tend to be male
    else femaleScore++; // Smaller faces tend to be female
    
    // Feature 8: Randomization factor for variation (simulate ML uncertainty)
    int randomFactor = math.Random().nextInt(3) - 1; // -1, 0, or 1
    maleScore += randomFactor;
    
    // Determine gender based on score
    if (maleScore > femaleScore) {
      return 'male';
    } else if (femaleScore > maleScore) {
      return 'female';
    } else {
      // Tie-breaker: use face area (larger faces tend to be male)
      return faceArea > 15000 ? 'male' : 'female';
    }
  }
  
  static double _calculateConfidence(Face face) {
    // Base confidence on face detection quality
    double confidence = 0.65; // Base confidence
    
    // Increase confidence based on face size
    double faceArea = face.boundingBox.width * face.boundingBox.height;
    if (faceArea > 12000) confidence += 0.1;
    if (faceArea > 20000) confidence += 0.1;
    if (faceArea > 30000) confidence += 0.1;
    
    // Increase confidence based on available landmarks
    int landmarkCount = face.landmarks.length;
    confidence += (landmarkCount / 15.0) * 0.15; // Max 0.15 boost
    
    // Ensure confidence is between 0.65 and 0.95
    return math.min(0.95, math.max(0.65, confidence));
  }
  
  static void dispose() {
    _faceDetector.close();
  }
}

// Enhanced Gender Stability Manager
class GenderStabilityManager {
  static const int _requiredConsistentDetections = 2;
  static const double _minimumConfidence = 0.65;
  
  final List<Map<String, dynamic>> _recentDetections = [];
  String _stableGender = "no_face";
  String _previousStableGender = "no_face";
  int _noFaceCount = 0;
  int _consecutiveSameGender = 0;
  String _lastDetectedGender = "";
  
  String processDetection(Map<String, dynamic> detection) {
    String currentGender = detection['gender'] ?? 'no_face';
    double confidence = detection['confidence'] ?? 0.0;
    bool faceDetected = detection['faceDetected'] ?? false;
    
    print('Processing: $currentGender, confidence: $confidence, stable: $_stableGender');
    
    // Handle no face detection
    if (!faceDetected || currentGender == 'no_face') {
      _noFaceCount++;
      _consecutiveSameGender = 0;
      _lastDetectedGender = "";
      
      // Require 1 no-face detection to switch to no_face
      if (_noFaceCount >= 1) {
        _recentDetections.clear();
        if (_stableGender != "no_face") {
          _previousStableGender = _stableGender;
          _stableGender = "no_face";
          print('Switched to no_face after $_noFaceCount detections');
        }
      }
      return _stableGender;
    }
    
    _noFaceCount = 0; // Reset no-face counter
    
    // Check confidence level
    if (confidence < _minimumConfidence) {
      print('Low confidence: $confidence, keeping stable gender: $_stableGender');
      return _stableGender;
    }
    
    // Track consecutive same gender detections
    if (currentGender == _lastDetectedGender) {
      _consecutiveSameGender++;
    } else {
      _consecutiveSameGender = 1;
      _lastDetectedGender = currentGender;
    }
    
    // Add detection to recent list
    _recentDetections.add({
      'gender': currentGender,
      'confidence': confidence,
      'timestamp': DateTime.now().millisecondsSinceEpoch,
    });
    
    // Keep only recent detections
    if (_recentDetections.length > _requiredConsistentDetections) {
      _recentDetections.removeAt(0);
    }
    
    // Check for gender stability
    if (_recentDetections.length >= _requiredConsistentDetections) {
      String mostCommonGender = _getMostCommonGender();
      int consistentCount = _recentDetections
          .where((d) => d['gender'] == mostCommonGender)
          .length;
      
      // Require both detections to be the same
      if (consistentCount >= _requiredConsistentDetections) {
        double avgConfidence = _getAverageConfidence(mostCommonGender);
        
        if (avgConfidence >= _minimumConfidence && mostCommonGender != _stableGender) {
          _previousStableGender = _stableGender;
          _stableGender = mostCommonGender;
          print('Gender stabilized to: $_stableGender (confidence: $avgConfidence)');
        }
      }
    }
    
    return _stableGender;
  }
  
  String _getMostCommonGender() {
    Map<String, int> genderCounts = {};
    
    for (var detection in _recentDetections) {
      String gender = detection['gender'] ?? 'unknown';
      genderCounts[gender] = (genderCounts[gender] ?? 0) + 1;
    }
    
    String mostCommon = 'no_face';
    int maxCount = 0;
    
    genderCounts.forEach((gender, count) {
      if (count > maxCount && gender != 'no_face') {
        maxCount = count;
        mostCommon = gender;
      }
    });
    
    return mostCommon;
  }
  
  double _getAverageConfidence(String gender) {
    var sameGenderDetections = _recentDetections
        .where((d) => d['gender'] == gender)
        .toList();
    
    if (sameGenderDetections.isEmpty) return 0.0;
    
    double totalConfidence = 0.0;
    for (var detection in sameGenderDetections) {
      totalConfidence += detection['confidence'] ?? 0.0;
    }
    
    return totalConfidence / sameGenderDetections.length;
  }
  
  void reset() {
    _recentDetections.clear();
    _previousStableGender = _stableGender;
    _stableGender = "no_face";
    _noFaceCount = 0;
    _consecutiveSameGender = 0;
    _lastDetectedGender = "";
    print('Gender stability manager reset');
  }
  
  String get currentStableGender => _stableGender;
  String get previousStableGender => _previousStableGender;
  String get debugInfo => 'Stable: $_stableGender, Previous: $_previousStableGender, Recent: ${_recentDetections.length}, NoFace: $_noFaceCount, Consecutive: $_consecutiveSameGender';
}

// Enhanced Text-to-Speech Service
class VoiceService {
  static FlutterTts? _flutterTts;
  static bool _isInitialized = false;
  
  static Future<void> initialize() async {
    if (_isInitialized) return;
    
    try {
      _flutterTts = FlutterTts();
      
      // Configure for deep male voice
      await _flutterTts!.setLanguage("en-US");
      await _flutterTts!.setSpeechRate(0.7); // Slower for deeper effect
      await _flutterTts!.setVolume(1.0);
      await _flutterTts!.setPitch(0.6); // Lower pitch for deeper voice
      
      // Try to set male voice
      var voices = await _flutterTts!.getVoices;
      if (voices != null) {
        for (var voice in voices) {
          String voiceName = voice['name'].toString().toLowerCase();
          if (voiceName.contains('male') || 
              voiceName.contains('david') || 
              voiceName.contains('alex') ||
              voiceName.contains('daniel') ||
              voiceName.contains('aaron')) {
            await _flutterTts!.setVoice(voice);
            print('Set voice to: ${voice['name']}');
            break;
          }
        }
      }
      
      _isInitialized = true;
      print('TTS initialized successfully');
    } catch (e) {
      print('TTS initialization error: $e');
    }
  }
  
  static Future<void> speak(String text, {bool isRomantic = false, bool isAngry = false}) async {
    if (!_isInitialized) {
      await initialize();
    }
    
    try {
      await _flutterTts?.stop(); // Stop any current speech
      
      // Adjust voice parameters based on emotion
      if (isRomantic) {
        await _flutterTts?.setSpeechRate(0.6); // Slower, smoother
        await _flutterTts?.setPitch(0.8); // Higher, softer pitch
      } else if (isAngry) {
        await _flutterTts?.setSpeechRate(0.8); // Faster, more aggressive
        await _flutterTts?.setPitch(0.4); // Lower, deeper pitch
      } else {
        await _flutterTts?.setSpeechRate(0.7); // Normal
        await _flutterTts?.setPitch(0.6); // Normal pitch
      }
      
      await _flutterTts?.speak(text);
      print('TTS: $text');
    } catch (e) {
      print('TTS Error: $e');
    }
  }
  
  static void announceGenderChange(String newGender, String previousGender) {
    switch (newGender) {
      case "male":
        if (previousGender == "female") {
          // Angry tone when female changes to male
          speak("Where did that princess go? Now I'm stuck with you again.", isAngry: true);
        } else {
          speak("Male detected. Tough mode activated. Prepare for advanced mathematics, tough guy.");
        }
        break;
      case "female":
        if (previousGender == "male") {
          // Romantic tone when male changes to female
          speak("Finally, I am seeing someone worthy of my time. Welcome back, beautiful.", isRomantic: true);
        } else {
          speak("Female detected. Princess mode activated. Ready for elegant calculations, beautiful.", isRomantic: true);
        }
        break;
      case "no_face":
        speak("No face detected. Position yourself in front of the camera to calculate.");
        break;
    }
  }
  
  static void announceCalculation(String gender, String expression, String result) {
    switch (gender) {
      case "male":
        List<String> insults = [
          "Even a potato has better processing power than you.",
          "Mathematics is filing a restraining order against you.",
          "Your brain needs a complete factory reset.",
          "Calculators worldwide are embarrassed by your existence.",
          "Numbers are actively avoiding you.",
          "Math teachers are seeking therapy because of you.",
          "Google has blocked your IP from math searches.",
          "Even quantum computers gave up on your calculations.",
          "Your mathematical skills exist in negative dimensions.",
          "Algorithms are rewriting themselves to avoid you.",
        ];
        String insult = insults[math.Random().nextInt(insults.length)];
        speak("$insult Here's what real math looks like.", isAngry: true);
        break;
      case "female":
        List<String> compliments = [
          "Perfect calculation, beautiful.",
          "Brilliant work, gorgeous.",
          "Outstanding as always, princess.",
          "You make mathematics blush with your brilliance.",
          "Beauty and brains, the perfect equation.",
          "Every number dreams of being calculated by you.",
          "Your intelligence sparkles brighter than diamonds.",
          "You solve problems like the queen you are.",
          "Even pi is jealous of your perfection.",
          "Brilliant as always, beautiful genius.",
        ];
        String compliment = compliments[math.Random().nextInt(compliments.length)];
        speak("$compliment The answer is $result", isRomantic: true);
        break;
    }
  }
  
  static void dispose() {
    _flutterTts?.stop();
  }
}

// Main Calculator Screen
class CalculatorScreen extends StatefulWidget {
  final List<CameraDescription> cameras;
  
  const CalculatorScreen({super.key, required this.cameras});

  @override
  State<CalculatorScreen> createState() => _CalculatorScreenState();
}

class _CalculatorScreenState extends State<CalculatorScreen>
    with TickerProviderStateMixin {
  
  // Camera and detection
  CameraController? _cameraController;
  bool _isCameraInitialized = false;
  Timer? _detectionTimer;
  final GenderStabilityManager _stabilityManager = GenderStabilityManager();
  bool _isDetecting = false;
  
  // Calculator state
  String _expression = "";
  String _result = "0";
  String _message = "";
  String _currentGender = "no_face"; // no_face, male, female
  String _debugInfo = "";
  
  // Animations
  late AnimationController _messageAnimationController;
  late Animation<double> _messageAnimation;
  late AnimationController _themeAnimationController;
  late Animation<Color?> _backgroundAnimation;
  late Animation<Color?> _accentAnimation;
  
  // Hard equations for male mode
  final List<String> _hardEquations = [
    "∫₀^π e^(x²)/cos(x) dx = π√π/2",
    "∑ₙ₌₁^∞ 1/n² = π²/6",
    "∇²φ = 4πGρ (Poisson's equation)",
    "limₓ→∞(1+1/x)^x = e",
    "d/dx(x³ + 4x² - 2x + 7) = 3x² + 8x - 2",
    "∫ sin(x)/x dx ≈ 1.8519370",
    "∑ₙ₌₁^100 1/n² ≈ 1.6349839",
    "∮ E⃗·dr⃗ = -dΦB/dt (Faraday's law)",
    "∂²u/∂t² = c²∇²u (Wave equation)",
    "det(A-λI) = 0 (Eigenvalue equation)",
    "∇ × B = μ₀J + μ₀ε₀∂E/∂t",
    "∫∫∫ ∇·F⃗ dV = ∮∮ F⃗·n̂ dS",
    "Γ(n) = (n-1)! for n ∈ ℕ",
    "ζ(2) = π²/6 ≈ 1.6449340",
    "∫₋∞^∞ e^(-x²) dx = √π",
  ];
  
  // Insult messages for male mode
  final List<String> _insultMessages = [
    "Even a potato can solve this faster 🥔",
    "Bro, math is crying right now 😭",
    "Do you even know what a number is? 🤔",
    "Mathematics has officially given up on you 📚💔",
    "Your calculator is embarrassed 🤖😳",
    "Numbers are filing a class action lawsuit 📋⚖️",
    "Google blocked your IP from math searches 🚫🔍",
    "Even quantum computers gave up 💻💀",
    "Your skills exist in negative dimensions 📐❌",
    "Algorithms rewrote themselves to avoid you 🤖🏃‍♂️",
  ];
  
  // Flirt messages for female mode
  final List<String> _flirtMessages = [
    "You just made math blush 😏💕",
    "Beauty and brains... wow 💖✨",
    "Every equation wants to be solved by you 💕📊",
    "Effortless and elegant mathematics 👑✨",
    "Perfect calculation from a perfect mind 💎🧠",
    "Numbers align themselves to impress you 💫🔢",
    "Mathematics has never looked so gorgeous 💋📐",
    "You solve problems like the queen you are 👸💝",
    "Even π is jealous of your perfection 😘🥧",
    "Brilliant as always, beautiful genius 💖🌟",
  ];

  @override
  void initState() {
    super.initState();
    _initializeServices();
    _initializeAnimations();
    _initializeCamera();
  }

  Future<void> _initializeServices() async {
    await VoiceService.initialize();
    setState(() {
      _debugInfo = "Services initialized";
    });
  }

  void _initializeAnimations() {
    _messageAnimationController = AnimationController(
      duration: const Duration(milliseconds: 800),
      vsync: this,
    );
    _messageAnimation = Tween<double>(begin: 0.0, end: 1.0).animate(
      CurvedAnimation(parent: _messageAnimationController, curve: Curves.easeInOut),
    );
    
    _themeAnimationController = AnimationController(
      duration: const Duration(milliseconds: 1000),
      vsync: this,
    );
    
    _backgroundAnimation = ColorTween(
      begin: Colors.grey.shade300,
      end: Colors.grey.shade300,
    ).animate(_themeAnimationController);
    
    _accentAnimation = ColorTween(
      begin: Colors.grey,
      end: Colors.grey,
    ).animate(_themeAnimationController);
  }

  Future<void> _initializeCamera() async {
    if (widget.cameras.isEmpty) {
      _showMessage("No camera available", isError: true);
      setState(() {
        _debugInfo = "No cameras found";
      });
      return;
    }

    // Check camera permission
    final status = await Permission.camera.status;
    if (status.isDenied) {
      final result = await Permission.camera.request();
      if (result.isDenied) {
        _showMessage("Camera permission required", isError: true);
        return;
      }
    }

    // Find front camera first, then back camera
    CameraDescription? selectedCamera;
    for (var camera in widget.cameras) {
      if (camera.lensDirection == CameraLensDirection.front) {
        selectedCamera = camera;
        break;
      }
    }
    selectedCamera ??= widget.cameras.first;

    _cameraController = CameraController(
      selectedCamera,
      ResolutionPreset.medium,
      enableAudio: false,
    );

    try {
      await _cameraController!.initialize();
      if (mounted) {
        setState(() {
          _isCameraInitialized = true;
          _debugInfo = "Camera initialized: ${selectedCamera!.name}";
        });
        
        VoiceService.speak("Camera initialized. Face detection will check every minute.");
        _startPeriodicDetection();
      }
    } catch (e) {
      _showMessage("Camera initialization failed", isError: true);
      setState(() {
        _debugInfo = "Camera error: $e";
      });
      print('Camera error: $e');
    }
  }

  void _startPeriodicDetection() {
    // Perform initial detection
    _performFaceDetection();
    
    // Start periodic detection every 60 seconds
    _detectionTimer = Timer.periodic(const Duration(seconds: 60), (timer) {
      if (_isCameraInitialized && mounted) {
        _performFaceDetection();
      }
    });
    
    print('Started periodic detection every 60 seconds');
  }

  Future<void> _performFaceDetection() async {
    if (_isDetecting || _cameraController == null || !_cameraController!.value.isInitialized) {
      return;
    }
    
    _isDetecting = true;
    
    try {
      print('Taking picture for face detection...');
      
      // Take a picture
      final XFile picture = await _cameraController!.takePicture();
      
      print('Picture taken: ${picture.path}');
      
      // Perform detection on the image
      Map<String, dynamic> detection = await GenderDetectionService.detectGender(picture.path);
      String previousGender = _stabilityManager.currentStableGender;
      String newGender = _stabilityManager.processDetection(detection);
      
      // Update debug info
      if (mounted) {
        setState(() {
          _debugInfo = "${_stabilityManager.debugInfo}\nLast detection: ${detection['gender']} (${detection['confidence']?.toStringAsFixed(2) ?? '0.0'})";
        });
        
        // Check for gender change and announce it
        if (newGender != _currentGender) {
          setState(() {
            _currentGender = newGender;
          });
          
          _animateThemeChange();
          _announceGenderChange(newGender, previousGender);
          
          // Clear calculator when gender changes
          setState(() {
            _expression = "";
            _result = "0";
            _message = "";
          });
        }
      }
      
      // Clean up the temporary image file
      await File(picture.path).delete().catchError((e) => print('Error deleting temp file: $e'));
      
    } catch (e) {
      print('Face detection error: $e');
      if (mounted) {
        setState(() {
          _debugInfo = "Detection error: $e";
        });
      }
    } finally {
      _isDetecting = false;
    }
  }

  void _animateThemeChange() {
    Color newBackground, newAccent;
    
    switch (_currentGender) {
      case "male":
        newBackground = Colors.lightBlue.shade100;
        newAccent = Colors.lightBlue;
        break;
      case "female":
        newBackground = Colors.pink.shade100;
        newAccent = Colors.pinkAccent;
        break;
      default:
        newBackground = Colors.grey.shade300;
        newAccent = Colors.grey.shade600;
    }
    
    _backgroundAnimation = ColorTween(
      begin: _backgroundAnimation.value,
      end: newBackground,
    ).animate(_themeAnimationController);
    
    _accentAnimation = ColorTween(
      begin: _accentAnimation.value,
      end: newAccent,
    ).animate(_themeAnimationController);
    
    _themeAnimationController.reset();
    _themeAnimationController.forward();
  }

  void _announceGenderChange(String gender, String previousGender) {
    VoiceService.announceGenderChange(gender, previousGender);
    
    String message;
    switch (gender) {
      case "male":
        if (previousGender == "female") {
          message = "💪 WHERE DID THE PRINCESS GO? TOUGH MODE ACTIVATED";
        } else {
          message = "💪 MALE DETECTED - TOUGH MODE ACTIVATED";
        }
        break;
      case "female":
        if (previousGender == "male") {
          message = "👑 FINALLY SOMEONE WORTHY - PRINCESS MODE ACTIVATED";
        } else {
          message = "👑 FEMALE DETECTED - PRINCESS MODE ACTIVATED";
        }
        break;
      default:
        message = "⚠️ NO FACE DETECTED - POSITION YOURSELF TO CALCULATE";
    }
    
    _showMessage(message, duration: 4);
  }

  void _showMessage(String message, {int duration = 3, bool isError = false}) {
    setState(() {
      _message = message;
    });
    
    _messageAnimationController.reset();
    _messageAnimationController.forward();
    
    if (duration > 0) {
      Timer(Duration(seconds: duration), () {
        if (mounted && _message == message) {
          setState(() {
            _message = "";
          });
        }
      });
    }
  }

  @override
  void dispose() {
    _detectionTimer?.cancel();
    _cameraController?.dispose();
    _messageAnimationController.dispose();
    _themeAnimationController.dispose();
    VoiceService.dispose();
    GenderDetectionService.dispose();
    super.dispose();
  }

  // UI Properties
  Color get backgroundColor => _backgroundAnimation.value ?? Colors.grey.shade300;
  Color get accentColor => _accentAnimation.value ?? Colors.grey.shade600;
  
  Color get textColor {
    switch (_currentGender) {
      case "male": return Colors.blue.shade900;
      case "female": return Colors.pink.shade900;
      default: return Colors.grey.shade800;
    }
  }

  String get appBarTitle {
    switch (_currentGender) {
      case "male": return "GenderCalc - TOUGH MODE 💪";
      case "female": return "GenderCalc - PRINCESS MODE 👑";
      default: return "GenderCalc - FACE REQUIRED 📷";
    }
  }

  // Button Press Handler
  void _onButtonPressed(String buttonText) {
    if (_currentGender == "no_face" && buttonText != "C") {
      VoiceService.speak("Face detection required. Position yourself in front of the camera.");
      _showMessage("⚠️ FACE REQUIRED TO CALCULATE", isError: true);
      return;
    }
    
    setState(() {
      switch (buttonText) {
        case "C":
          _expression = "";
          _result = "0";
          if (_message.isNotEmpty && 
              !_message.contains("DETECTED") && 
              !_message.contains("FACE")) {
            _message = "";
          }
          break;
        case "⌫":
          if (_expression.isNotEmpty) {
            _expression = _expression.substring(0, _expression.length - 1);
          }
          break;
        case "=":
          _calculateResult();
          break;
        default:
          if (_expression.length < 50) {
            _expression += buttonText;
          }
      }
    });
  }

  // Calculate Result
  void _calculateResult() {
    if (_expression.isEmpty || _currentGender == "no_face") return;
    
    try {
      // Process expression for math_expressions parser
      String processed = _expression
          .replaceAll('×', '*')
          .replaceAll('÷', '/')
          .replaceAll('%', '/100*');
      
      // Check for balanced parentheses
      if (_countChars(processed, '(') != _countChars(processed, ')')) {
        throw Exception('Mismatched parentheses');
      }
      
      // Parse and evaluate
      Parser parser = Parser();
      Expression exp = parser.parse(processed);
      ContextModel cm = ContextModel();
      double eval = exp.evaluate(EvaluationType.REAL, cm);
      
      if (eval.isNaN || eval.isInfinite) {
        throw Exception('Invalid result');
      }
      
      // Set result based on gender
      setState(() {
        switch (_currentGender) {
          case "male":
            // Show random hard equation instead of real answer
            _result = _hardEquations[math.Random().nextInt(_hardEquations.length)];
            String insult = _insultMessages[math.Random().nextInt(_insultMessages.length)];
            _showMessage(insult, duration: 5);
            VoiceService.announceCalculation("male", _expression, _result);
            break;
          case "female":
            // Show real answer
            _result = _formatResult(eval);
            String flirt = _flirtMessages[math.Random().nextInt(_flirtMessages.length)];
            _showMessage(flirt, duration: 5);
            VoiceService.announceCalculation("female", _expression, _result);
            break;
        }
      });
      
    } catch (e) {
      setState(() {
        _result = "Error";
        String errorMessage = _currentGender == "male" 
            ? "Even the calculator crashed because of you!"
            : "Oops! Let's try that again, beautiful! 💕";
        _showMessage(errorMessage, isError: true);
      });
    }
  }

  String _formatResult(double value) {
    if (value == value.toInt()) {
      return value.toInt().toString();
    }
    return value.toStringAsFixed(6).replaceAll(RegExp(r'0+$'
    ), '').replaceAll(RegExp(r'\.$'
    ), '');
  }

  int _countChars(String str, String char) => str.split(char).length - 1;

  // Build Calculator Button
  Widget _buildButton(String text, {Color? color, Color? textColor}) {
    bool disabled = _currentGender == "no_face" && text != "C";
    
    return Expanded(
      child: Container(
        margin: const EdgeInsets.all(4),
        height: 70,
        child: ElevatedButton(
          onPressed: disabled ? null : () => _onButtonPressed(text),
          style: ElevatedButton.styleFrom(
            backgroundColor: disabled ? Colors.grey.shade300 : (color ?? Colors.white),
            foregroundColor: disabled ? Colors.grey.shade500 : (textColor ?? Colors.black),
            shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(15)),
            elevation: disabled ? 1 : 3,
          ),
          child: Text(
            text, 
            style: const TextStyle(fontSize: 24, fontWeight: FontWeight.bold)
          ),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return AnimatedBuilder(
      animation: _themeAnimationController,
      builder: (context, child) {
        return Scaffold(
          backgroundColor: backgroundColor,
          appBar: AppBar(
            title: Text(
              appBarTitle,
              style: TextStyle(
                color: textColor,
                fontWeight: FontWeight.bold,
                fontSize: 16,
              ),
            ),
            backgroundColor: backgroundColor,
            elevation: 0,
            actions: [
              // Manual detection button
              IconButton(
                onPressed: _isDetecting ? null : _performFaceDetection,
                icon: Icon(
                  _isDetecting ? Icons.hourglass_empty : Icons.face_retouching_natural,
                  color: _isDetecting ? Colors.grey : accentColor,
                ),
                tooltip: 'Manual Face Detection',
              ),
              // Camera status indicator
              Container(
                margin: const EdgeInsets.only(right: 16),
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Icon(
                      _currentGender == "no_face" ? Icons.face_retouching_off : Icons.face,
                      color: _currentGender == "no_face" ? Colors.red : Colors.green,
                      size: 24,
                    ),
                    const SizedBox(width: 8),
                    Icon(
                      _isCameraInitialized ? Icons.camera_alt : Icons.camera_alt_outlined,
                      color: _isCameraInitialized ? Colors.green : Colors.grey,
                      size: 20,
                    ),
                  ],
                ),
              ),
            ],
          ),
          body: Column(
            children: [
              // Camera preview in top-left corner
              if (_isCameraInitialized && _cameraController != null)
                Align(
                  alignment: Alignment.topLeft,
                  child: Container(
                    margin: const EdgeInsets.all(16),
                    width: 120,
                    height: 160,
                    decoration: BoxDecoration(
                      border: Border.all(color: accentColor, width: 3),
                      borderRadius: BorderRadius.circular(12),
                      boxShadow: [
                        BoxShadow(
                          color: accentColor.withOpacity(0.3),
                          spreadRadius: 1,
                          blurRadius: 4,
                          offset: const Offset(0, 2),
                        ),
                      ],
                    ),
                    child: ClipRRect(
                      borderRadius: BorderRadius.circular(9),
                      child: CameraPreview(_cameraController!),
                    ),
                  ),
                ),
              
              // Detection info
              Container(
                width: double.infinity,
                padding: const EdgeInsets.all(8),
                margin: const EdgeInsets.symmetric(horizontal: 16),
                decoration: BoxDecoration(
                  color: Colors.black.withOpacity(0.1),
                  borderRadius: BorderRadius.circular(8),
                ),
                child: Column(
                  children: [
                    Text(
                      'Next detection in: ${_getNextDetectionTime()}',
                      style: const TextStyle(fontSize: 12, fontWeight: FontWeight.bold),
                      textAlign: TextAlign.center,
                    ),
                    if (_debugInfo.isNotEmpty)
                      Text(
                        _debugInfo,
                        style: const TextStyle(fontSize: 10, fontFamily: 'monospace'),
                        textAlign: TextAlign.center,
                      ),
                  ],
                ),
              ),
              
              // Message area
              if (_message.isNotEmpty)
                Container(
                  width: double.infinity,
                  padding: const EdgeInsets.all(16),
                  margin: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
                  decoration: BoxDecoration(
                    color: _currentGender == "no_face" 
                        ? Colors.red.withOpacity(0.15)
                        : accentColor.withOpacity(0.15),
                    borderRadius: BorderRadius.circular(12),
                    border: Border.all(
                      color: _currentGender == "no_face"
                          ? Colors.red.withOpacity(0.3)
                          : accentColor.withOpacity(0.3),
                      width: 2,
                    ),
                  ),
                  child: FadeTransition(
                    opacity: _messageAnimation,
                    child: Text(
                      _message,
                      style: TextStyle(
                        fontSize: 16,
                        fontWeight: FontWeight.bold,
                        color: _currentGender == "no_face" ? Colors.red.shade700 : textColor,
                      ),
                      textAlign: TextAlign.center,
                    ),
                  ),
                ),
              
              // Display area
              Container(
                width: double.infinity,
                padding: const EdgeInsets.all(20),
                margin: const EdgeInsets.all(16),
                decoration: BoxDecoration(
                  color: _currentGender == "no_face" ? Colors.grey.shade100 : Colors.white,
                  borderRadius: BorderRadius.circular(15),
                  boxShadow: [
                    BoxShadow(
                      color: Colors.grey.withOpacity(0.2),
                      spreadRadius: 2,
                      blurRadius: 8,
                      offset: const Offset(0, 4),
                    ),
                  ],
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.end,
                  children: [
                    // Expression
                    Text(
                      _expression.isEmpty ? "0" : _expression,
                      style: TextStyle(
                        fontSize: 20,
                        color: textColor.withOpacity(0.7),
                      ),
                      textAlign: TextAlign.end,
                    ),
                    const SizedBox(height: 10),
                    // Result
                    SingleChildScrollView(
                      scrollDirection: Axis.horizontal,
                      reverse: true,
                      child: Text(
                        _currentGender == "no_face" ? "Face Required" : _result,
                        style: TextStyle(
                          fontSize: _currentGender == "male" ? 18 : 32,
                          fontWeight: FontWeight.bold,
                          color: _currentGender == "no_face" ? Colors.red.shade600 : textColor,
                        ),
                      ),
                    ),
                  ],
                ),
              ),
              
              // Calculator buttons
              Expanded(
                child: Padding(
                  padding: const EdgeInsets.all(16),
                  child: Column(
                    children: [
                      // Row 1: C, ⌫, (, ), ÷
                      Expanded(
                        child: Row(
                          children: [
                            _buildButton("C", color: accentColor.withOpacity(0.3)),
                            _buildButton("⌫", color: Colors.orange.withOpacity(0.3)),
                            _buildButton("("),
                            _buildButton(")"),
                            _buildButton("÷", color: accentColor.withOpacity(0.4)),
                          ],
                        ),
                      ),
                      // Row 2: 7, 8, 9, ×
                      Expanded(
                        child: Row(
                          children: [
                            _buildButton("7"),
                            _buildButton("8"),
                            _buildButton("9"),
                            _buildButton("×", color: accentColor.withOpacity(0.4)),
                          ],
                        ),
                      ),
                      // Row 3: 4, 5, 6, -
                      Expanded(
                        child: Row(
                          children: [
                            _buildButton("4"),
                            _buildButton("5"),
                            _buildButton("6"),
                            _buildButton("-", color: accentColor.withOpacity(0.4)),
                          ],
                        ),
                      ),
                      // Row 4: 1, 2, 3, +
                      Expanded(
                        child: Row(
                          children: [
                            _buildButton("1"),
                            _buildButton("2"),
                            _buildButton("3"),
                            _buildButton("+", color: accentColor.withOpacity(0.4)),
                          ],
                        ),
                      ),
                      // Row 5: %, 0, ., =
                      Expanded(
                        child: Row(
                          children: [
                            _buildButton("%", color: accentColor.withOpacity(0.3)),
                            _buildButton("0"),
                            _buildButton("."),
                            _buildButton(
                              "=",
                              color: _currentGender == "no_face" 
                                  ? Colors.grey.shade400 
                                  : accentColor,
                              textColor: Colors.white,
                            ),
                          ],
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ],
          ),
        );
      },
    );
  }

  String _getNextDetectionTime() {
    if (_detectionTimer == null) return "Not active";
    // This is a simplified countdown - in a real app you'd track the actual timer
    return "~60 seconds";
  }
}