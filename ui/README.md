# Trust-Aware Financial Advisor - Modern Web UI

A professional, modern web interface for the enhanced Trust-Aware Financial Advisor API with ethical AI safeguards.

## Features

### [NEW] Enhanced API Integration
- **Trust-Confidence Separation**: Independent ethical analysis of predictions
- **Real-Time Market Data**: Live market conditions and risk assessment
- **SHAP/LIME Explainability**: Model transparency and feature importance
- **AI-Powered Recommendations**: GPT-4 enhanced investment strategies
- **Ethical Safeguards**: Comprehensive AI safety measures

### Modern UI/UX
- **Responsive Design**: Works seamlessly on desktop, tablet, and mobile
- **Interactive Components**: Real-time updates and smooth animations
- **Professional Layout**: Clean, intuitive interface with Tailwind CSS
- **Modern Frameworks**: Alpine.js for reactivity, Chart.js for visualizations

### Key Features
- **Dashboard**: Real-time API status and quick actions
- **Predictions**: Interactive form with enhanced ML predictions
- **Trust Analysis**: Detailed ethical AI analysis visualization
- **AI Recommendations**: Smart investment strategies with confidence scores
- **Sample Clients**: Quick testing with pre-configured profiles

## Quick Start

### Prerequisites
- Python 3.8+
- Enhanced API server running on `http://localhost:8004`

### Installation

1. **Start the Enhanced API**:
   ```bash
   cd src/api && python main.py
   ```

2. **Install UI Dependencies**:
   ```bash
   cd ui
   pip install -r requirements.txt
   ```

3. **Start the Web UI**:
   ```bash
   python app.py
   ```

4. **Open Browser**:
   Navigate to `http://localhost:5000`

### Auto-Start Scripts

**Windows:**
```bash
start_ui.bat
```

**Linux/macOS:**
```bash
chmod +x start_ui.sh
./start_ui.sh
```

## UI Structure

### Main Navigation
- **Dashboard**: API status, quick actions, recent analysis
- **Trust Analysis**: Detailed ethical AI analysis
- **Predictions**: Client input form and results
- **AI Recommendations**: Smart investment strategies

### Key Components

#### Dashboard
- Real-time API health monitoring
- Model status and feature counts
- Quick action buttons for sample clients
- Recent analysis history

#### Predictions Tab
- Comprehensive client information form
- Real-time prediction results
- Trust-confidence analysis display
- Market data integration

#### Trust Analysis Tab
- Ethical safeguards visualization
- Market context analysis
- Model explainability metrics
- Calibration status

#### AI Recommendations Tab
- AI-powered investment strategies
- Risk level categorization
- Confidence scores and rationale
- Ethical considerations

## API Integration

### Endpoints Used
- `GET /health` - API health check
- `GET /models` - Model information
- `GET /stats` - API statistics
- `POST /predict` - Enhanced predictions
- `GET /api/sample-clients` - Sample client data

### Response Handling
- Real-time error handling
- Loading states and spinners
- Graceful fallbacks for API failures
- User-friendly error messages

## Design Features

### Modern Technologies
- **Tailwind CSS**: Utility-first styling
- **Alpine.js**: Reactive components
- **Chart.js**: Data visualization
- **Font Awesome**: Professional icons

### Responsive Design
- Mobile-first approach
- Flexible grid layouts
- Touch-friendly interactions
- Optimized for all screen sizes

### User Experience
- Smooth animations and transitions
- Interactive hover effects
- Loading indicators
- Clear visual hierarchy

## Security & Ethics

### Ethical AI Features
- Trust-confidence separation visualization
- Ethical safeguards display
- Calibration status indicators
- Transparency metrics

### Data Privacy
- Client ID generation
- Session-based data handling
- No persistent storage of sensitive data
- Secure API communication

## Development

### File Structure
```
ui/
|-- app.py                 # Main Flask application
|-- requirements.txt       # Python dependencies
|-- start_ui.bat          # Windows startup script
|-- start_ui.sh           # Linux/macOS startup script
|-- templates/
|   |-- index.html        # Main UI template
|   |-- 404.html          # 404 error page
|   |-- 500.html          # 500 error page
```

### Customization
- Modify `app.py` for additional endpoints
- Update `templates/index.html` for UI changes
- Adjust Tailwind config for theme customization
- Add new components in the HTML template

## Troubleshooting

### Common Issues

1. **API Connection Failed**:
   - Ensure API server is running on `http://localhost:8004`
   - Check network connectivity
   - Verify API endpoints are accessible

2. **Dependencies Missing**:
   - Run `pip install -r requirements.txt`
   - Ensure Python 3.8+ is installed

3. **Port Conflicts**:
   - Change port in `app.py` (line 300)
   - Ensure port 5000 is available

### Debug Mode
Enable debug mode in `app.py`:
```python
app.run(debug=True, host='0.0.0.0', port=5000)
```

## Performance

### Optimization
- Lazy loading of components
- Efficient API calls
- Minimal external dependencies
- Optimized asset loading

### Monitoring
- API health checks
- Response time tracking
- Error logging
- Performance metrics

## Future Enhancements

### Planned Features
- Real-time WebSocket updates
- Advanced chart visualizations
- Client portfolio tracking
- Historical analysis
- Export functionality
- Multi-language support

### Integration Opportunities
- Banking APIs
- Market data providers
- CRM systems
- Analytics platforms

## Support

For issues and questions:
1. Check API server status
2. Review browser console logs
3. Verify network connectivity
4. Consult API documentation

---

**Trust-Aware Financial Advisor UI** - Modern, ethical, and intelligent financial advisory platform.
