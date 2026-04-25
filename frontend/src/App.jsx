import { useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { ShieldCheck, ShieldAlert, Loader2, Send } from 'lucide-react';

function App() {
  const [text, setText] = useState('');
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const analyzeNews = async () => {
    if (!text.trim()) return;
    setLoading(true);
    setError('');
    setResult(null);

    try {
      const response = await fetch('http://127.0.0.1:8000/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text }),
      });

      if (!response.ok) throw new Error("Failed to connect to the AI.");
      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError("AI Engine is offline. Please start the backend server.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 via-slate-800 to-slate-900 flex flex-col items-center justify-center p-4">
      {/* Header */}
      <motion.div 
        initial={{ y: -50, opacity: 0 }}
        animate={{ y: 0, opacity: 1 }}
        className="text-center mb-10"
      >
        <h1 className="text-5xl font-extrabold text-transparent bg-clip-text bg-gradient-to-r from-blue-400 to-emerald-400 mb-2">
          Veritas AI
        </h1>
        <p className="text-slate-400 text-lg max-w-xl">
          Advanced neural network detecting misinformation and verifying digital content authenticity.
        </p>
      </motion.div>

      {/* Main Container */}
      <motion.div 
        initial={{ scale: 0.95, opacity: 0 }}
        animate={{ scale: 1, opacity: 1 }}
        className="glass-panel w-full max-w-2xl p-6 relative overflow-hidden"
      >
        {/* Glow effect */}
        <div className="absolute top-0 left-1/2 -translate-x-1/2 w-[200%] h-32 bg-blue-500/20 blur-[100px] pointer-events-none" />

        <textarea
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Paste an article, headline, or tweet here to analyze its credibility..."
          className="w-full h-48 bg-slate-950/50 text-slate-200 placeholder-slate-500 rounded-xl p-4 mb-4 border border-slate-700/50 focus:outline-none focus:border-blue-500 focus:ring-1 focus:ring-blue-500 transition-all resize-none text-lg"
        />

        <div className="flex justify-between items-center">
          <p className="text-xs text-slate-500 font-mono">
            {text.length} chars
          </p>
          <button
            onClick={analyzeNews}
            disabled={!text.trim() || loading}
            className="flex items-center gap-2 bg-gradient-to-r from-blue-600 to-emerald-500 hover:from-blue-500 hover:to-emerald-400 text-white px-6 py-3 rounded-lg font-semibold shadow-lg shadow-blue-500/30 transition-all active:scale-95 disabled:opacity-50 disabled:cursor-not-allowed disabled:active:scale-100"
          >
            {loading ? <Loader2 className="w-5 h-5 animate-spin" /> : <Send className="w-5 h-5" />}
            {loading ? 'Analyzing...' : 'Analyze Credibility'}
          </button>
        </div>
      </motion.div>

      {/* Results Section */}
      <AnimatePresence>
        {error && (
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -20 }}
            className="mt-6 p-4 bg-red-500/10 border border-red-500/50 rounded-xl text-red-400 max-w-2xl w-full text-center"
          >
            {error}
          </motion.div>
        )}

        {result && !error && (
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.95 }}
            className={`mt-8 w-full max-w-2xl glass-panel p-8 text-center border ${
              result.prediction === 'REAL' ? 'border-emerald-500/50' : 'border-red-500/50'
            }`}
          >
            <div className="flex justify-center mb-4">
              {result.prediction === 'REAL' ? (
                <ShieldCheck className="w-20 h-20 text-emerald-400 drop-shadow-[0_0_15px_rgba(52,211,153,0.5)]" />
              ) : (
                <ShieldAlert className="w-20 h-20 text-red-400 drop-shadow-[0_0_15px_rgba(248,113,113,0.5)]" />
              )}
            </div>
            
            <h2 className={`text-4xl font-bold mb-2 ${
              result.prediction === 'REAL' ? 'text-emerald-400' : 'text-red-400'
            }`}>
              {result.prediction === 'REAL' ? 'Likely Authentic' : 'High Risk of Misinformation'}
            </h2>
            
            <p className="text-slate-400 mb-6 text-lg">
              The AI calculates a <span className="font-bold text-white">{result.confidence}%</span> confidence score.
            </p>

            {/* Confidence Bar */}
            <div className="w-full bg-slate-800 rounded-full h-3 mb-2 overflow-hidden">
              <motion.div 
                initial={{ width: 0 }}
                animate={{ width: `${result.confidence}%` }}
                transition={{ duration: 1, ease: "easeOut" }}
                className={`h-3 rounded-full ${
                  result.prediction === 'REAL' ? 'bg-emerald-500' : 'bg-red-500'
                }`}
              />
            </div>
            <div className="flex justify-between text-xs text-slate-500 font-mono">
              <span>0%</span>
              <span>Confidence</span>
              <span>100%</span>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

export default App;
