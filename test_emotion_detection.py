"""Unit tests for the emotion_detector function."""
import unittest
from unittest.mock import patch, Mock
from EmotionDetection.emotion_detection import emotion_detector


def make_mock_response(dominant):
    """Create a mock API response with the given dominant emotion."""
    scores = {'anger': 0.1, 'disgust': 0.1, 'fear': 0.1, 'joy': 0.1, 'sadness': 0.1}
    scores[dominant] = 0.9
    mock_resp = Mock()
    mock_resp.status_code = 200
    import json
    mock_resp.text = json.dumps({
        'emotionPredictions': [{'emotion': scores}]
    })
    return mock_resp


class TestEmotionDetection(unittest.TestCase):
    """Test cases for emotion_detector function."""

    @patch('EmotionDetection.emotion_detection.requests.post')
    def test_joy_emotion(self, mock_post):
        """Test that joy is detected as dominant emotion."""
        mock_post.return_value = make_mock_response('joy')
        result = emotion_detector("I am glad this happened")
        self.assertEqual(result['dominant_emotion'], 'joy')

    @patch('EmotionDetection.emotion_detection.requests.post')
    def test_anger_emotion(self, mock_post):
        """Test that anger is detected as dominant emotion."""
        mock_post.return_value = make_mock_response('anger')
        result = emotion_detector("I am really mad about this")
        self.assertEqual(result['dominant_emotion'], 'anger')

    @patch('EmotionDetection.emotion_detection.requests.post')
    def test_disgust_emotion(self, mock_post):
        """Test that disgust is detected as dominant emotion."""
        mock_post.return_value = make_mock_response('disgust')
        result = emotion_detector("I feel disgusted just hearing about this")
        self.assertEqual(result['dominant_emotion'], 'disgust')

    @patch('EmotionDetection.emotion_detection.requests.post')
    def test_sadness_emotion(self, mock_post):
        """Test that sadness is detected as dominant emotion."""
        mock_post.return_value = make_mock_response('sadness')
        result = emotion_detector("I am so sad about this")
        self.assertEqual(result['dominant_emotion'], 'sadness')

    @patch('EmotionDetection.emotion_detection.requests.post')
    def test_fear_emotion(self, mock_post):
        """Test that fear is detected as dominant emotion."""
        mock_post.return_value = make_mock_response('fear')
        result = emotion_detector("I am really scared about this")
        self.assertEqual(result['dominant_emotion'], 'fear')


if __name__ == '__main__':
    unittest.main()
