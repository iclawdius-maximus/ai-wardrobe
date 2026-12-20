import React, { useState, useRef, useCallback, useEffect } from 'react';
import {
  View,
  Text,
  StyleSheet,
  TouchableOpacity,
  ActivityIndicator,
  Alert,
  Image,
  ScrollView,
} from 'react-native';
import { CameraView, useCameraPermissions } from 'expo-camera';
import * as FileSystem from 'expo-file-system/legacy';
import { supabase } from '../../lib/supabase';
import { useAuth } from '../../lib/authContext';
import { useNavigation } from '@react-navigation/native';
import {
  classifyBodyPhotoError,
  ExistingBodyPhotoInfo,
  resolveExistingBodyPhoto,
} from '../../lib/bodyPhoto';

type ScanPhase = 'instructions' | 'camera' | 'uploading';

// Decode base64 to Uint8Array (React Native compatible)
function decodeBase64(base64: string): Uint8Array {
  const binaryStr = atob(base64);
  const bytes = new Uint8Array(binaryStr.length);
  for (let i = 0; i < binaryStr.length; i++) {
    bytes[i] = binaryStr.charCodeAt(i);
  }
  return bytes;
}

const EMPTY_EXISTING_PHOTO: ExistingBodyPhotoInfo = {
  hasExistingPhoto: false,
  existingPhotoUrl: null,
  source: null,
  hasCompletedScan: false,
};

export default function BodyScanScreen() {
  const [phase, setPhase] = useState<ScanPhase>('instructions');
  const [isRecording, setIsRecording] = useState(false);
  const [videoUri, setVideoUri] = useState<string | null>(null);
  const [isUploading, setIsUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [checkingExisting, setCheckingExisting] = useState(true);
  const [existingPhoto, setExistingPhoto] = useState<ExistingBodyPhotoInfo>(EMPTY_EXISTING_PHOTO);
  const [permission, requestPermission] = useCameraPermissions();
  const [facing, setFacing] = useState<'front' | 'back'>('front');
  const cameraRef = useRef<CameraView>(null);
  const { session } = useAuth();
  const navigation = useNavigation();

  // Detect any existing valid body photo / completed scan on file so onboarding never force-loops
  useEffect(() => {
    let active = true;

    const loadExistingBodyPhoto = async () => {
      if (!session?.user?.id) {
        if (active) setCheckingExisting(false);
        return;
      }

      try {
        const { data, error: profileErr } = await supabase
          .from('profiles')
          .select('model_photo_url, body_scan_photos, body_scan_status')
          .eq('id', session.user.id)
          .single();

        if (!active) return;
        if (!profileErr && data) {
          setExistingPhoto(resolveExistingBodyPhoto(data));
        }
      } catch {
        // Fail-open to normal instructions if profile lookup fails
      } finally {
        if (active) setCheckingExisting(false);
      }
    };

    void loadExistingBodyPhoto();

    return () => {
      active = false;
    };
  }, [session?.user?.id]);

  const hasEscapeHatch = existingPhoto.hasExistingPhoto || existingPhoto.hasCompletedScan;

  const handleKeepExistingPhoto = useCallback(() => {
    navigation.navigate('MainTabs' as never);
  }, [navigation]);

  const handleStartScan = async () => {
    try {
      if (!permission?.granted) {
        const result = await requestPermission();
        if (!result.granted) {
          Alert.alert(
            'Camera Required',
            'Body scan needs camera access. Please enable camera permissions in Settings.',
            [{ text: 'OK' }]
          );
          return;
        }
      }
      setPhase('camera');
      setVideoUri(null);
      setError(null);
    } catch (err) {
      const classified = classifyBodyPhotoError(err);
      setError(classified.message);
      Alert.alert(classified.title, classified.message);
    }
  };

  const toggleFacing = useCallback(() => {
    setFacing((prev) => (prev === 'front' ? 'back' : 'front'));
  }, []);

  const startRecording = useCallback(async () => {
    if (!cameraRef.current || isRecording) return;
    try {
      setIsRecording(true);
      const video = await cameraRef.current.recordAsync({
        maxDuration: 30,
      });
      if (video?.uri) {
        setVideoUri(video.uri);
        setIsRecording(false);
      }
    } catch (err) {
      setIsRecording(false);
      const msg = err instanceof Error ? err.message : 'Failed to record video';
      Alert.alert('Recording Error', msg);
    }
  }, [isRecording]);

  const stopRecording = useCallback(async () => {
    if (!cameraRef.current || !isRecording) return;
    try {
      await cameraRef.current.stopRecording();
    } catch {
      // stopRecording may throw if already stopped
    }
    setIsRecording(false);
  }, [isRecording]);

  const retakeVideo = useCallback(() => {
    setVideoUri(null);
    setError(null);
  }, []);

  const uploadScan = useCallback(async () => {
    if (!session?.user?.id || !videoUri) return;

    setIsUploading(true);
    setPhase('uploading');
    setError(null);

    try {
      const fileName = `body-scan/${session.user.id}/${Date.now()}.mp4`;

      // Read existing scan paths for post-success cleanup ONLY — never wipe prior valid data
      // before the replacement upload succeeds.
      const { data: existing } = await supabase
        .from('profiles')
        .select('body_scan_photos')
        .eq('id', session.user.id)
        .single();

      const oldScanVideoUrl = existing?.body_scan_photos?.[0] ?? null;

      // Read file as base64 and upload to storage BEFORE mutating profile fields
      const base64 = await FileSystem.readAsStringAsync(videoUri, {
        encoding: FileSystem.EncodingType.Base64,
      });

      const { error: uploadErr } = await supabase.storage
        .from('body-scans')
        .upload(fileName, decodeBase64(base64), {
          contentType: 'video/mp4',
          upsert: true,
        });

      if (uploadErr) throw uploadErr;

      const {
        data: { publicUrl },
      } = supabase.storage.from('body-scans').getPublicUrl(fileName);

      const { error: updateError } = await supabase
        .from('profiles')
        .update({
          body_scan_status: 'uploaded',
          body_scan_progress: 0,
          body_scan_message: 'Upload complete, waiting for processing...',
          body_scan_photos: [publicUrl],
          body_scan_updated_at: new Date().toISOString(),
        })
        .eq('id', session.user.id);

      if (updateError) throw updateError;

      // Best-effort cleanup of previous scan video only after the new upload & profile update succeed
      if (oldScanVideoUrl && /\.mp4(\?.*)?$/i.test(oldScanVideoUrl)) {
        const oldPath = oldScanVideoUrl.split('/').slice(-2).join('/').split('?')[0];
        if (oldPath && oldPath !== fileName) {
          await supabase.storage.from('body-scans').remove([oldPath]).catch(() => {});
        }
      }

      navigation.navigate('ScanProgress' as never);
    } catch (err) {
      const classified = classifyBodyPhotoError(err);
      setError(classified.message);
      setPhase('camera');
      setIsUploading(false);
      Alert.alert(classified.title, classified.message);
    }
  }, [session, videoUri, navigation]);

  if (phase === 'camera' && permission?.granted) {
    return (
      <View style={styles.cameraContainer}>
        <CameraView
          ref={cameraRef}
          style={styles.camera}
          facing={facing}
          mode="video"
          videoQuality="720p"
        >
          <View style={styles.cameraOverlay}>
            <TouchableOpacity
              style={styles.cameraBackButton}
              onPress={() => {
                if (hasEscapeHatch) {
                  handleKeepExistingPhoto();
                } else {
                  setPhase('instructions');
                }
              }}
            >
              <Text style={styles.flipButtonText}>
                {hasEscapeHatch ? 'Keep Existing' : '← Back'}
              </Text>
            </TouchableOpacity>

            <TouchableOpacity style={styles.flipButton} onPress={toggleFacing}>
              <Text style={styles.flipButtonText}>⟳ Flip</Text>
            </TouchableOpacity>

            {error && (
              <View style={styles.cameraErrorBanner}>
                <Text style={styles.cameraErrorText}>{error}</Text>
              </View>
            )}

            {videoUri ? (
              <View style={styles.previewOverlay}>
                <Text style={styles.previewText}>Video captured!</Text>
                <View style={styles.previewButtons}>
                  <TouchableOpacity style={styles.retakeButton} onPress={retakeVideo}>
                    <Text style={styles.retakeButtonText}>Retake</Text>
                  </TouchableOpacity>
                  <TouchableOpacity style={styles.uploadButton} onPress={uploadScan}>
                    <Text style={styles.uploadButtonText}>Use Video</Text>
                  </TouchableOpacity>
                </View>
              </View>
            ) : (
              <>
                <Text style={styles.cameraHint}>
                  {isRecording
                    ? 'Recording... slowly turn 360°'
                    : 'Press record, then slowly turn 360°'}
                </Text>

                <View style={styles.cameraControls}>
                  <TouchableOpacity
                    style={[styles.recordButton, isRecording && styles.recordingActive]}
                    onPress={isRecording ? stopRecording : startRecording}
                  >
                    <View style={[styles.recordInner, isRecording && styles.recordInnerActive]} />
                  </TouchableOpacity>
                </View>

                {isRecording && <Text style={styles.recordingIndicator}>● REC</Text>}
              </>
            )}
          </View>
        </CameraView>
      </View>
    );
  }

  if (phase === 'uploading') {
    return (
      <View style={styles.container}>
        <ActivityIndicator size="large" color="#007AFF" />
        <Text style={styles.uploadingText}>Uploading your scan...</Text>
        <TouchableOpacity
          style={styles.cancelUploadButton}
          onPress={() => {
            setPhase('camera');
            setIsUploading(false);
            setError(null);
          }}
        >
          <Text style={styles.cancelUploadText}>Cancel</Text>
        </TouchableOpacity>
        {hasEscapeHatch && (
          <TouchableOpacity
            style={styles.secondaryEscapeButton}
            onPress={handleKeepExistingPhoto}
            testID="uploading-keep-existing-btn"
          >
            <Text style={styles.secondaryEscapeText}>Keep Existing Photo</Text>
          </TouchableOpacity>
        )}
      </View>
    );
  }

  return (
    <ScrollView contentContainerStyle={styles.container}>
      <Text style={styles.title}>Body Scan Setup</Text>

      {checkingExisting ? (
        <ActivityIndicator size="small" color="#007AFF" style={styles.checkingIndicator} />
      ) : hasEscapeHatch ? (
        <View style={styles.existingPhotoCard} testID="existing-body-photo-card">
          <Text style={styles.existingPhotoTitle}>Body photo already on file</Text>
          <Text style={styles.existingPhotoSubtitle}>
            You already have a valid body photo saved. You can keep using it and skip re-capture, or record a new scan below.
          </Text>
          {existingPhoto.existingPhotoUrl && (
            <Image
              source={{ uri: existingPhoto.existingPhotoUrl }}
              style={styles.existingPhotoPreview}
              resizeMode="contain"
            />
          )}
          <TouchableOpacity
            style={styles.button}
            onPress={handleKeepExistingPhoto}
            testID="keep-existing-photo-btn"
          >
            <Text style={styles.buttonText}>Keep Existing Photo</Text>
          </TouchableOpacity>
        </View>
      ) : null}

      <View style={styles.instructionsContainer}>
        <Text style={styles.instructionsTitle}>Instructions</Text>
        <Text style={styles.instructions}>Record a 360° video of yourself:</Text>
        <Text style={styles.bullet}>• Wear form-fitting clothing</Text>
        <Text style={styles.bullet}>• Stand in good lighting</Text>
        <Text style={styles.bullet}>• Slowly turn 360° in front of the camera</Text>
        <Text style={styles.bullet}>• Keep arms slightly away from your body</Text>
        <Text style={styles.bullet}>• Use the flip button to switch cameras</Text>
      </View>

      {error && (
        <View style={styles.errorContainer}>
          <Text style={styles.errorText}>{error}</Text>
          <TouchableOpacity style={styles.retryButton} onPress={() => setError(null)}>
            <Text style={styles.retryButtonText}>Dismiss</Text>
          </TouchableOpacity>
        </View>
      )}

      <TouchableOpacity
        style={hasEscapeHatch ? styles.secondaryButton : styles.button}
        onPress={handleStartScan}
        testID="start-body-scan-btn"
      >
        <Text style={hasEscapeHatch ? styles.secondaryButtonText : styles.buttonText}>
          {hasEscapeHatch ? 'Replace with New Body Scan' : 'Start Body Scan'}
        </Text>
      </TouchableOpacity>
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: {
    flexGrow: 1,
    backgroundColor: 'white',
    padding: 20,
    justifyContent: 'center',
  },
  title: {
    fontSize: 24,
    fontWeight: 'bold',
    textAlign: 'center',
    marginBottom: 24,
  },
  checkingIndicator: {
    marginBottom: 16,
  },
  existingPhotoCard: {
    backgroundColor: '#F0F7FF',
    borderWidth: 1,
    borderColor: '#B8DAFF',
    borderRadius: 12,
    padding: 16,
    marginBottom: 20,
    alignItems: 'center',
  },
  existingPhotoTitle: {
    fontSize: 17,
    fontWeight: '700',
    color: '#0B4F9C',
    marginBottom: 6,
  },
  existingPhotoSubtitle: {
    fontSize: 14,
    color: '#3A5A7C',
    textAlign: 'center',
    lineHeight: 20,
    marginBottom: 14,
  },
  existingPhotoPreview: {
    width: 120,
    height: 160,
    borderRadius: 8,
    backgroundColor: '#E5EDF5',
    marginBottom: 14,
  },
  instructionsContainer: {
    backgroundColor: '#f8f9fa',
    borderRadius: 12,
    padding: 20,
    marginBottom: 24,
  },
  instructionsTitle: {
    fontSize: 18,
    fontWeight: '600',
    marginBottom: 10,
  },
  instructions: {
    fontSize: 16,
    color: '#666',
    marginBottom: 10,
  },
  bullet: {
    fontSize: 15,
    color: '#555',
    marginBottom: 8,
    paddingLeft: 10,
  },
  uploadingText: {
    fontSize: 16,
    color: '#666',
    marginTop: 15,
    textAlign: 'center',
  },
  button: {
    backgroundColor: '#007AFF',
    paddingVertical: 15,
    paddingHorizontal: 30,
    borderRadius: 8,
    alignItems: 'center',
    width: '100%',
  },
  buttonText: {
    color: 'white',
    fontSize: 16,
    fontWeight: 'bold',
  },
  secondaryButton: {
    backgroundColor: '#f0f0f0',
    paddingVertical: 14,
    paddingHorizontal: 24,
    borderRadius: 8,
    alignItems: 'center',
    width: '100%',
  },
  secondaryButtonText: {
    color: '#333',
    fontSize: 15,
    fontWeight: '600',
  },
  errorContainer: {
    backgroundColor: '#ffebee',
    padding: 15,
    borderRadius: 8,
    marginBottom: 20,
    alignItems: 'center',
  },
  errorText: {
    color: '#c62828',
    fontSize: 16,
    textAlign: 'center',
    marginBottom: 10,
  },
  retryButton: {
    backgroundColor: '#c62828',
    paddingVertical: 8,
    paddingHorizontal: 16,
    borderRadius: 4,
  },
  retryButtonText: {
    color: 'white',
    fontSize: 14,
    fontWeight: 'bold',
  },
  cameraContainer: {
    flex: 1,
    backgroundColor: 'black',
  },
  camera: {
    flex: 1,
  },
  cameraOverlay: {
    flex: 1,
    justifyContent: 'flex-end',
    paddingBottom: 50,
    alignItems: 'center',
  },
  cameraBackButton: {
    position: 'absolute',
    top: 60,
    left: 20,
    backgroundColor: 'rgba(0,0,0,0.5)',
    paddingVertical: 8,
    paddingHorizontal: 14,
    borderRadius: 8,
  },
  flipButton: {
    position: 'absolute',
    top: 60,
    right: 20,
    backgroundColor: 'rgba(0,0,0,0.5)',
    paddingVertical: 8,
    paddingHorizontal: 16,
    borderRadius: 8,
  },
  flipButtonText: {
    color: 'white',
    fontSize: 16,
    fontWeight: '600',
  },
  cameraErrorBanner: {
    backgroundColor: 'rgba(198,40,40,0.9)',
    paddingHorizontal: 16,
    paddingVertical: 10,
    borderRadius: 8,
    marginHorizontal: 20,
    marginBottom: 14,
  },
  cameraErrorText: {
    color: 'white',
    fontSize: 14,
    textAlign: 'center',
  },
  cameraHint: {
    color: 'white',
    fontSize: 16,
    textAlign: 'center',
    marginBottom: 20,
    backgroundColor: 'rgba(0,0,0,0.5)',
    paddingHorizontal: 20,
    paddingVertical: 10,
    borderRadius: 8,
  },
  cameraControls: {
    alignItems: 'center',
    marginBottom: 20,
  },
  recordButton: {
    width: 80,
    height: 80,
    borderRadius: 40,
    borderWidth: 4,
    borderColor: 'white',
    justifyContent: 'center',
    alignItems: 'center',
  },
  recordingActive: {
    borderColor: '#ff4444',
  },
  recordInner: {
    width: 70,
    height: 70,
    borderRadius: 35,
    backgroundColor: '#ff4444',
  },
  recordInnerActive: {
    width: 30,
    height: 30,
    borderRadius: 6,
    backgroundColor: '#ff4444',
  },
  recordingIndicator: {
    color: '#ff4444',
    fontSize: 18,
    fontWeight: 'bold',
    marginBottom: 10,
  },
  previewOverlay: {
    alignItems: 'center',
    marginBottom: 40,
  },
  previewText: {
    color: 'white',
    fontSize: 18,
    fontWeight: 'bold',
    marginBottom: 20,
    backgroundColor: 'rgba(0,0,0,0.5)',
    paddingHorizontal: 20,
    paddingVertical: 10,
    borderRadius: 8,
  },
  previewButtons: {
    flexDirection: 'row',
    gap: 20,
  },
  retakeButton: {
    backgroundColor: 'rgba(255,255,255,0.3)',
    paddingVertical: 12,
    paddingHorizontal: 30,
    borderRadius: 8,
  },
  retakeButtonText: {
    color: 'white',
    fontSize: 16,
    fontWeight: 'bold',
  },
  uploadButton: {
    backgroundColor: '#007AFF',
    paddingVertical: 12,
    paddingHorizontal: 30,
    borderRadius: 8,
  },
  uploadButtonText: {
    color: 'white',
    fontSize: 16,
    fontWeight: 'bold',
  },
  cancelUploadButton: {
    marginTop: 24,
    paddingVertical: 12,
    paddingHorizontal: 24,
    borderRadius: 8,
    borderWidth: 1,
    borderColor: '#ccc',
    alignSelf: 'center',
  },
  cancelUploadText: {
    color: '#666',
    fontSize: 14,
    fontWeight: '600',
  },
  secondaryEscapeButton: {
    marginTop: 12,
    paddingVertical: 10,
    paddingHorizontal: 20,
    alignSelf: 'center',
  },
  secondaryEscapeText: {
    color: '#007AFF',
    fontSize: 15,
    fontWeight: '600',
  },
});
