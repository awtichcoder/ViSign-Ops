// Chuyển kết quả HolisticLandmarker (bản web) thành bản tin keypoint gửi về backend.
// Dùng chung cho giao diện GĐ4 và bài kiểm tra so khớp (frontend/parity/).
//
// Phải khớp bản Python (data_collection/extractor.py + backend/keypoints/normalize.join_raw):
//   - pose: 33 điểm -> cắt còn 25 (thân trên, 0..24)
//   - mặt: 478 điểm (có mống mắt) -> cắt còn 468
//   - tay: 21 điểm; không phát hiện -> null (backend điền 0, giống _to_array -> None -> join_raw)
//   - tọa độ: chuẩn hóa [0, 1] theo kích thước KHUNG HÌNH GỐC (không theo canvas hiển thị),
//     khung hình đưa vào MediaPipe KHÔNG lật gương (chỉ lật phần hiển thị bằng CSS)
// Chỉ keypoint rời trình duyệt; khung hình thì không.

export const POSE_N = 25;
export const FACE_N = 468;
export const HAND_N = 21;
export const MESSAGE_VERSION = 1;

/** Tùy chọn giống HolisticExtractor (Python): chế độ VIDEO, ngưỡng 0.5. */
export function holisticOptions(modelAssetPath, delegate = "GPU") {
  return {
    baseOptions: { modelAssetPath, delegate },
    runningMode: "VIDEO",
    minPoseDetectionConfidence: 0.5,
    minFaceDetectionConfidence: 0.5,
    minHandLandmarksConfidence: 0.5,
  };
}

function firstPerson(list) {
  // Holistic chỉ có 1 người: [[...điểm]] hoặc [] khi không phát hiện
  if (!list || list.length === 0) return null;
  const pts = list[0];
  return pts && pts.length > 0 ? pts : null;
}

function flatten(points, n, digits) {
  if (points === null) return null;
  const used = points.length >= n ? points.slice(0, n) : points; // thiếu điểm: gửi nguyên, backend từ chối
  const k = 10 ** digits;
  const out = new Array(used.length * 3);
  for (let i = 0; i < used.length; i++) {
    const p = used[i];
    out[3 * i] = Math.round(p.x * k) / k;
    out[3 * i + 1] = Math.round(p.y * k) / k;
    out[3 * i + 2] = Math.round(p.z * k) / k;
  }
  return out;
}

/**
 * @param result HolisticLandmarkerResult
 * @param timestampMs mốc thời gian đã đưa vào detectForVideo (tăng dần)
 * @param aspect rộng / cao của khung hình gốc
 * @param digits số chữ số thập phân (5 -> sai số làm tròn ≤ 5e-6, nhỏ hơn nhiều so với nhiễu MediaPipe)
 */
export function toKeypointMessage(result, timestampMs, aspect, digits = 5) {
  const pose = firstPerson(result.poseLandmarks);
  const face = firstPerson(result.faceLandmarks);
  const left = firstPerson(result.leftHandLandmarks);
  const right = firstPerson(result.rightHandLandmarks);
  return {
    v: MESSAGE_VERSION,
    ts: Math.round(timestampMs),
    aspect,
    pose: flatten(pose, POSE_N, digits),
    face: flatten(face, FACE_N, digits),
    left_hand: flatten(left, HAND_N, digits),
    right_hand: flatten(right, HAND_N, digits),
  };
}

/** Số điểm MediaPipe trả về trước khi cắt (chỉ để kiểm thử: 33 pose, 478 mặt). */
export function rawCounts(result) {
  const n = (list) => (firstPerson(list) || []).length;
  return {
    pose: n(result.poseLandmarks),
    face: n(result.faceLandmarks),
    left_hand: n(result.leftHandLandmarks),
    right_hand: n(result.rightHandLandmarks),
  };
}
