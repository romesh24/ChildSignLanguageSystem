import torch
import json
from datetime import datetime

class AdvancedFeedbackSystem:
    def __init__(self, sign_classes, error_types):
        self.sign_classes = sign_classes
        self.error_types = error_types
        self.feedback_history = []
    
    def generate_detailed_feedback(self, sign_pred, error_pred, confidence_threshold=0.7):
        """Generate comprehensive formative feedback"""
        try:
            # Get probabilities
            sign_probs = torch.softmax(sign_pred, dim=0)
            max_prob, sign_idx = torch.max(sign_probs, 0)
            predicted_sign = self.sign_classes[sign_idx]
            
            error_probs = torch.sigmoid(error_pred)
            
            feedback = {
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'predicted_sign': predicted_sign,
                'confidence': f"{max_prob.item()*100:.1f}%",
                'is_clear': bool((max_prob > confidence_threshold).item()),
                'errors_detected': [],
                'improvement_suggestions': [],
                'positive_feedback': []
            }
            
            # Sign clarity feedback
            if max_prob > confidence_threshold:
                feedback['positive_feedback'].append(f"Excellent! Your '{predicted_sign}' sign is very clear.")
            else:
                feedback['improvement_suggestions'].append("The sign wasn't clear. Try to make your movements more precise and consistent.")
            
            # Specific error feedback
            error_mapping = {
                0: {"type": "handshape", "advice": "Focus on finger positioning and curvature"},
                1: {"type": "location", "advice": "Pay attention to where your hands are placed relative to your body"},
                2: {"type": "movement", "advice": "Work on the direction and smoothness of your hand movement"},
                3: {"type": "orientation", "advice": "Check the palm and finger direction"}
            }
            
            for i, error_prob in enumerate(error_probs):
                if error_prob > 0.5:
                    error_info = error_mapping.get(i, {"type": "unknown", "advice": "Practice this sign more"})
                    feedback['errors_detected'].append(error_info['type'])
                    feedback['improvement_suggestions'].append(f"• {error_info['advice']} for better {error_info['type']}")
            
            # Positive reinforcement
            if len(feedback['errors_detected']) == 0 and feedback['is_clear']:
                feedback['positive_feedback'].append("Perfect execution! Your articulation is excellent.")
            
            # Save to history
            self.feedback_history.append(feedback)
            self.save_feedback_history()
            
            return feedback
            
        except Exception as e:
            return {'error': f"Feedback generation failed: {str(e)}"}
    
    def save_feedback_history(self):
        """Save feedback history to file"""
        try:
            with open('results/feedback_examples/feedback_history.json', 'w') as f:
                json.dump(self.feedback_history, f, indent=2)
        except Exception as e:
            print(f"Error saving feedback history: {e}")
    
    def generate_progress_report(self):
        """Generate learning progress report"""
        if not self.feedback_history:
            return "No feedback data available"
        
        total_sessions = len(self.feedback_history)
        clear_signs = sum(1 for fb in self.feedback_history if fb['is_clear'])
        avg_errors = sum(len(fb['errors_detected']) for fb in self.feedback_history) / total_sessions
        
        report = {
            'total_practice_sessions': total_sessions,
            'sign_clarity_rate': f"{(clear_signs/total_sessions)*100:.1f}%",
            'average_errors_per_sign': f"{avg_errors:.1f}",
            'most_common_errors': self.get_most_common_errors(),
            'progress_trend': "Improving" if avg_errors < 2 else "Needs more practice"
        }
        
        return report
    
    def get_most_common_errors(self):
        """Identify most frequent errors"""
        all_errors = []
        for fb in self.feedback_history:
            all_errors.extend(fb['errors_detected'])
        
        from collections import Counter
        return dict(Counter(all_errors))

# Test the feedback system
if __name__ == "__main__":
    sign_classes = ['hello', 'thank you', 'please', 'yes', 'no', 'help', 'eat', 'drink']
    error_types = ['handshape', 'location', 'movement', 'orientation']
    
    feedback_system = AdvancedFeedbackSystem(sign_classes, error_types)
    print("Advanced Feedback System ready!")