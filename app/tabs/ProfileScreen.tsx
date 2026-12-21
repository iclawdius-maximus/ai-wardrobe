import React, { useState, useCallback } from 'react';
import {
  View,
  Text,
  StyleSheet,
  TouchableOpacity,
  ActivityIndicator,
  Image,
  Alert,
  ScrollView,
} from 'react-native';
import * as ImagePicker from 'expo-image-picker';
import * as ImageManipulator from 'expo-image-manipulator';
import * as FileSystem from 'expo-file-system/legacy';
import * as Updates from 'expo-updates';
import { supabase } from '../../lib/supabase';
import { useAuth } from '../../lib/authContext';
import {
  classifyBodyPhotoError,
  ClassifiedBodyPhotoError,
  computePortraitResizeAction,
  resolveExistingBodyPhoto,
  validateBodyPhoto,
  withCacheBuster,
} from '../../lib/bodyPhoto';
import {
  processAvatarTwin,
  EngineJobStageUpdate,
} from '../../lib/avatar/AvatarService';
import StageProgressChecklist from '../components/StageProgressChecklist';

interface PendingPhotoAsset {
  uri: string;
  width?: number;
  height?: number;
}

export default function ProfileScreen() {
  const { session } = useAuth();
  const [modelPhotoUrl, setModelPhotoUrl] = useState<string | null>(null);
  const [photoSource, setPhotoSource] = useState<'model_photo_url' | 'body_scan_photos' | null>(null);
  const [loading, setLoading] = useState(true);
  const [uploadingPhoto, setUploadingPhoto] = useState(false);
  const [uploadError, setUploadError] = useState<ClassifiedBodyPhotoError | null>(null);
  const [pendingAsset, setPendingAsset] = useState<PendingPhotoAsset | null>(null);
  const [processingStages, setProcessingStages] = useState<EngineJobStageUpdate | null>(null);
  const [processingFailed, setProcessingFailed] = useState(false);

  const fetchProfile = useCallback(async () => {
    if (!session?.user?.id) {
      setLoading(false);
      return;
    }
    try {
      const { data, error } = await supabase
        .from('profiles')
        .select('model_photo_url, body_scan_photos, body_scan_status')
        .eq('id', session.user.id)
        .single();

      if (error) return;
      const resolved = resolveExistingBodyPhoto(data);
      setModelPhotoUrl(resolved.existingPhotoUrl);
      setPhotoSource(resolved.source);
    } finally {
      setLoading(false);
    }
  }, [session]);

  React.useEffect(() => {
    fetchProfile();
  }, [fetchProfile]);

  const persistModelPhoto = useCallback(
    async (asset: PendingPhotoAsset) => {
      if (!session?.user?.id) return;

      setUploadingPhoto(true);
      setUploadError(null);
      setPendingAsset(asset);

      try {
        // Aspect-ratio-preserving resize so full-body proportions are never squashed to 1:1
        const resizeActions = computePortraitResizeAction(asset.width, asset.height);
        const compressed = await ImageManipulator.manipulateAsync(
          asset.uri,
          resizeActions,
          { compress: 0.85, format: ImageManipulator.SaveFormat.JPEG }
        );

        // Upload to Supabase storage
        const fileName = `${session.user.id}/model-photo.jpg`;
        const base64 = await FileSystem.readAsStringAsync(compressed.uri, {
          encoding: FileSystem.EncodingType.Base64,
        });
        const byteArray = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));

        const { error: uploadErrorRes } = await supabase.storage
          .from('body-scans')
          .upload(fileName, byteArray, { contentType: 'image/jpeg', upsert: true });

        if (uploadErrorRes) throw uploadErrorRes;

        // Get public URL with cache-buster so React Native Image & FASHN fetch the latest upload
        const {
          data: { publicUrl },
        } = supabase.storage.from('body-scans').getPublicUrl(fileName);
        const rawVersionedUrl = withCacheBuster(publicUrl);

        // Engine processing: person-only studio twin (clean background) replaces the
        // raw photo as the model-photo used by every downstream try-on render.
        setProcessingFailed(false);
        try {
          const twin = await processAvatarTwin(
            session.user.id,
            rawVersionedUrl,
            (update) => setProcessingStages(update)
          );

          const { error: updateError } = await supabase
            .from('profiles')
            .update({
              model_photo_url: twin.preview_uri,
              body_scan_photos: [rawVersionedUrl],
              body_scan_status: 'complete',
              body_scan_updated_at: new Date().toISOString(),
            })
            .eq('id', session.user.id);

          if (updateError) throw updateError;

          setModelPhotoUrl(twin.preview_uri);
          setPhotoSource('model_photo_url');
          setPendingAsset(null);
          setUploadError(null);
          setProcessingStages(null);
          Alert.alert('Success', 'Model photo processed! You can now render outfits.');
        } catch (processErr) {
          // Engine processing failed: keep the raw photo as fallback so the user
          // is never dead-ended, and record the failure state.
          setProcessingFailed(true);
          const { error: updateError } = await supabase
            .from('profiles')
            .update({
              model_photo_url: rawVersionedUrl,
              body_scan_photos: [rawVersionedUrl],
              body_scan_status: 'uploaded',
              body_scan_updated_at: new Date().toISOString(),
            })
            .eq('id', session.user.id);
          if (updateError) throw updateError;

          setModelPhotoUrl(rawVersionedUrl);
          setPhotoSource('model_photo_url');
          setPendingAsset(null);
          Alert.alert(
            'Saved',
            'Photo saved, but background removal did not finish. The raw photo will be used until processing is retried.'
          );
        }
      } catch (err) {
        const classified = classifyBodyPhotoError(err);
        setUploadError(classified);
        Alert.alert(classified.title, classified.message);
      } finally {
        setUploadingPhoto(false);
      }
    },
    [session]
  );

  const uploadModelPhoto = async (source: 'camera' | 'gallery') => {
    if (!session?.user?.id) return;

    try {
      setUploadError(null);

      let result: ImagePicker.ImagePickerResult;
      if (source === 'camera') {
        const { status } = await ImagePicker.requestCameraPermissionsAsync();
        if (status !== 'granted') {
          Alert.alert('Permission needed', 'Camera permission is required');
          return;
        }
        result = await ImagePicker.launchCameraAsync({
          mediaTypes: ['images'],
          allowsEditing: false,
          quality: 0.9,
        });
      } else {
        const { status } = await ImagePicker.requestMediaLibraryPermissionsAsync();
        if (status !== 'granted') {
          Alert.alert('Permission needed', 'Gallery permission is required');
          return;
        }
        result = await ImagePicker.launchImageLibraryAsync({
          mediaTypes: ['images'],
          allowsEditing: false,
          quality: 0.9,
        });
      }

      if (result.canceled || !result.assets?.length) return;

      const picked = result.assets[0];
      const nextAsset: PendingPhotoAsset = {
        uri: picked.uri,
        width: picked.width,
        height: picked.height,
      };

      // Non-blocking, EXIF-safe check: gallery picks always pass; live camera advisories offer "Use Photo Anyway"
      const check = await validateBodyPhoto(picked.uri, {
        source,
        width: picked.width,
        height: picked.height,
      });

      if (!check.ok && !check.isHardError && check.warning) {
        Alert.alert('Photo Tip', check.warning, [
          { text: 'Retake', style: 'cancel' },
          {
            text: 'Use Photo Anyway',
            onPress: () => {
              void persistModelPhoto(nextAsset);
            },
          },
        ]);
        return;
      }

      await persistModelPhoto(nextAsset);
    } catch (err) {
      const classified = classifyBodyPhotoError(err);
      setUploadError(classified);
      Alert.alert(classified.title, classified.message);
    }
  };

  const handleKeepExistingPhoto = () => {
    setUploadError(null);
    setPendingAsset(null);
  };

  return (
    <ScrollView contentContainerStyle={styles.container}>
      <Text style={styles.title}>Profile</Text>

      {/* Model Photo Section */}
      <View style={styles.section}>
        <Text style={styles.sectionTitle}>Model Photo</Text>
        <Text style={styles.sectionDescription}>
          A front-facing full-body photo used for virtual try-on rendering.
        </Text>

        {uploadingPhoto && processingStages && (
          <StageProgressChecklist
            stageEstimates={processingStages.stageEstimates}
            stageHistory={processingStages.stageHistory}
            currentStage={processingStages.stage}
            failed={processingFailed}
          />
        )}
        {modelPhotoUrl ? (
          <View style={styles.modelPhotoContainer}>
            <Image
              source={{ uri: modelPhotoUrl }}
              style={styles.modelPhoto}
              resizeMode="contain"
            />
            {photoSource === 'body_scan_photos' && (
              <Text style={styles.existingSourceBadge}>
                Using existing body photo on file
              </Text>
            )}
            <View style={styles.photoButtons}>
              <TouchableOpacity
                style={styles.secondaryButton}
                onPress={() => uploadModelPhoto('camera')}
                disabled={uploadingPhoto}
                testID="camera-photo-btn"
              >
                {uploadingPhoto ? (
                  <ActivityIndicator color="#333" />
                ) : (
                  <Text style={styles.secondaryButtonText}>📸 Retake</Text>
                )}
              </TouchableOpacity>
              <TouchableOpacity
                style={styles.secondaryButton}
                onPress={() => uploadModelPhoto('gallery')}
                disabled={uploadingPhoto}
                testID="choose-photo-btn"
              >
                <Text style={styles.secondaryButtonText}>🖼️ Choose</Text>
              </TouchableOpacity>
            </View>
          </View>
        ) : (
          <View style={styles.photoButtons}>
            <TouchableOpacity
              style={styles.photoButton}
              onPress={() => uploadModelPhoto('camera')}
              disabled={uploadingPhoto}
              testID="camera-photo-btn"
            >
              {uploadingPhoto ? (
                <ActivityIndicator color="white" />
              ) : (
                <Text style={styles.photoButtonText}>📸 Take Photo</Text>
              )}
            </TouchableOpacity>
            <TouchableOpacity
              style={styles.photoButton}
              onPress={() => uploadModelPhoto('gallery')}
              disabled={uploadingPhoto}
              testID="choose-photo-btn"
            >
              <Text style={styles.photoButtonText}>🖼️ Choose</Text>
            </TouchableOpacity>
          </View>
        )}

        {uploadError && (
          <View style={styles.errorBanner} testID="upload-error-banner">
            <Text style={styles.errorBannerTitle}>{uploadError.title}</Text>
            <Text style={styles.errorBannerText}>{uploadError.message}</Text>
            <View style={styles.errorActions}>
              {pendingAsset && uploadError.canRetry && (
                <TouchableOpacity
                  style={styles.retryActionButton}
                  onPress={() => persistModelPhoto(pendingAsset)}
                  disabled={uploadingPhoto}
                >
                  <Text style={styles.retryActionText}>Try Again</Text>
                </TouchableOpacity>
              )}
              {modelPhotoUrl && uploadError.shouldSuggestKeepExisting && (
                <TouchableOpacity
                  style={styles.keepActionButton}
                  onPress={handleKeepExistingPhoto}
                  disabled={uploadingPhoto}
                >
                  <Text style={styles.keepActionText}>Keep Existing Photo</Text>
                </TouchableOpacity>
              )}
            </View>
          </View>
        )}

        {!modelPhotoUrl && !loading && (
          <Text style={styles.hint}>
            ⚠️ You need a model photo to render outfits. Take or upload a full-body photo.
          </Text>
        )}
      </View>

      <View style={styles.divider} />

      {/* Version Info */}
      <View style={styles.versionContainer}>
        <Text style={styles.versionText}>
          Runtime: {Updates.runtimeVersion || 'N/A'}
        </Text>
        <Text style={styles.versionText}>
          Update: {Updates.updateId ? Updates.updateId.substring(0, 8) : 'embedded'}
        </Text>
        <Text style={styles.versionText}>
          Channel: {Updates.channel || 'N/A'}
        </Text>
      </View>
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: {
    flexGrow: 1,
    backgroundColor: 'white',
    padding: 20,
    justifyContent: 'space-between',
  },
  title: {
    fontSize: 24,
    fontWeight: 'bold',
    marginBottom: 20,
    marginTop: 10,
  },
  section: {
    marginBottom: 10,
  },
  sectionTitle: {
    fontSize: 17,
    fontWeight: '600',
    marginBottom: 4,
  },
  sectionDescription: {
    fontSize: 13,
    color: '#666',
    marginBottom: 12,
  },
  modelPhotoContainer: {
    alignItems: 'center',
  },
  modelPhoto: {
    width: 180,
    height: 240,
    borderRadius: 10,
    marginBottom: 10,
    backgroundColor: '#f0f0f0',
  },
  existingSourceBadge: {
    fontSize: 12,
    color: '#2E7D32',
    fontWeight: '600',
    marginBottom: 10,
  },
  photoButtons: {
    flexDirection: 'row',
    justifyContent: 'center',
    gap: 12,
  },
  photoButton: {
    backgroundColor: '#007AFF',
    paddingVertical: 12,
    paddingHorizontal: 20,
    borderRadius: 8,
    alignItems: 'center',
    minWidth: 120,
  },
  photoButtonText: {
    color: 'white',
    fontSize: 15,
    fontWeight: 'bold',
  },
  secondaryButton: {
    backgroundColor: '#f0f0f0',
    paddingVertical: 10,
    paddingHorizontal: 20,
    borderRadius: 8,
    alignItems: 'center',
  },
  secondaryButtonText: {
    color: '#333',
    fontSize: 14,
    fontWeight: '600',
  },
  errorBanner: {
    marginTop: 16,
    backgroundColor: '#FFF3F2',
    borderWidth: 1,
    borderColor: '#FFCDD2',
    borderRadius: 10,
    padding: 14,
  },
  errorBannerTitle: {
    fontSize: 14,
    fontWeight: '700',
    color: '#C62828',
    marginBottom: 4,
  },
  errorBannerText: {
    fontSize: 13,
    color: '#5F2120',
    lineHeight: 18,
    marginBottom: 10,
  },
  errorActions: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 10,
  },
  retryActionButton: {
    backgroundColor: '#007AFF',
    paddingVertical: 8,
    paddingHorizontal: 14,
    borderRadius: 6,
  },
  retryActionText: {
    color: 'white',
    fontSize: 13,
    fontWeight: '600',
  },
  keepActionButton: {
    backgroundColor: 'white',
    borderWidth: 1,
    borderColor: '#ccc',
    paddingVertical: 8,
    paddingHorizontal: 14,
    borderRadius: 6,
  },
  keepActionText: {
    color: '#333',
    fontSize: 13,
    fontWeight: '600',
  },
  hint: {
    fontSize: 13,
    color: '#FF3B30',
    marginTop: 12,
    textAlign: 'center',
  },
  divider: {
    height: 1,
    backgroundColor: '#f0f0f0',
    marginVertical: 20,
  },
  versionContainer: {
    paddingBottom: 20,
    alignItems: 'center',
  },
  versionText: {
    fontSize: 11,
    color: '#bbb',
    marginBottom: 2,
  },
});
