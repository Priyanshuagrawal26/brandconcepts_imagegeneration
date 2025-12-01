import React, { useState } from "react";
import "./index.css";

export default function App() {
  const [prompt, setPrompt] = useState("");
  const [image, setImage] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [sessionId, setSessionId] = useState(
    "sess_" + Math.random().toString(36).substring(2, 10)
  );
  const [isFirstImage, setIsFirstImage] = useState(true);

  const API = import.meta.env.VITE_API;

  // -----------------------------------
  // GENERATE FIRST IMAGE
  // -----------------------------------
  const handleGenerate = async () => {
    if (!prompt.trim()) {
      setError("Please enter a prompt.");
      return;
    }
    setError("");
    setLoading(true);
    setImage(null);

    try {
      const res = await fetch(`${API}/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt, session_id: sessionId }),
      });

      if (!res.ok) throw new Error("Generation failed");

      const blob = await res.blob();
      const imgUrl = URL.createObjectURL(blob);

      setImage(imgUrl);
      setIsFirstImage(false); // now follow-up mode
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  // -----------------------------------
  // FOLLOW-UP EDIT CALL
  // -----------------------------------
  const handleEdit = async () => {
    if (!prompt.trim()) {
      setError("Please enter edit instructions.");
      return;
    }
    setError("");
    setLoading(true);

    try {
      const res = await fetch(`${API}/edit`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt, session_id: sessionId }),
      });

      if (!res.ok) throw new Error("Edit failed");

      const blob = await res.blob();
      const imgUrl = URL.createObjectURL(blob);

      setImage(imgUrl);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  // -----------------------------------
  // DOWNLOAD IMAGE
  // -----------------------------------
  const handleDownload = () => {
    if (!image) return;
    const link = document.createElement("a");
    link.href = image;
    link.download = "ai_image.png";
    link.click();
  };

  return (
    <div className="w-screen min-h-screen flex items-center justify-center bg-gradient-to-r from-[#0f172a] via-[#1e1b4b] to-[#312e81] overflow-hidden text-gray-100">
      <div className="bg-white/10 backdrop-blur-md rounded-3xl shadow-2xl p-8 max-w-2xl w-full border border-white/20">
        <h1 className="text-4xl font-bold text-center mb-3 text-white tracking-tight">
          AI Image Generator
        </h1>
        <p className="text-center text-gray-300 mb-8">
          {isFirstImage
            ? "Describe the image you want to generate."
            : "Enter follow-up instructions to modify the same image."}
        </p>

        <div className="flex flex-col space-y-4">
          <textarea
  className="w-full p-4 rounded-xl bg-white/20 text-white placeholder-gray-400 border border-white/30 focus:outline-none focus:ring-2 focus:ring-indigo-400 resize-none text-base"
  rows={3}
  placeholder={
    isFirstImage
      ? "e.g. luxury trolley bag with inside view"
      : "e.g. make interior red, add a front pocket"
  }
  value={prompt}
  onChange={(e) => setPrompt(e.target.value)}
  onKeyDown={(e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault(); // prevent newline

      if (isFirstImage) {
        handleGenerate();
      } else {
        handleEdit();
      }
    }
  }}
/>


          {/* MAIN BUTTON */}
          {isFirstImage ? (
            <button
              onClick={handleGenerate}
              disabled={loading}
              className={`transition-all duration-300 ease-in-out py-3 rounded-xl font-semibold text-lg w-full flex items-center justify-center h-12 ${
                loading
                  ? "bg-gradient-to-r from-indigo-500 to-purple-500 opacity-70 cursor-not-allowed"
                  : "bg-gradient-to-r from-indigo-500 to-purple-500 hover:from-indigo-600 hover:to-purple-600"
              }`}
            >
              {loading ? "Generating..." : "Generate Image"}
            </button>
          ) : (
            <button
              onClick={handleEdit}
              disabled={loading}
              className={`transition-all duration-300 ease-in-out py-3 rounded-xl font-semibold text-lg w-full flex items-center justify-center h-12 ${
                loading
                  ? "bg-gradient-to-r from-green-500 to-blue-500 opacity-70 cursor-not-allowed"
                  : "bg-gradient-to-r from-green-500 to-blue-500 hover:from-green-600 hover:to-blue-600"
              }`}
            >
              {loading ? "Applying Edit..." : "Apply Edit"}
            </button>
          )}

          {error && <p className="text-red-400 text-center">{error}</p>}

          {image && (
            <div className="mt-8 flex flex-col items-center space-y-4">
              <img
                src={image}
                alt="Generated result"
                className="rounded-2xl shadow-lg border border-white/20 max-h-[500px] object-contain"
              />

              <button
                onClick={handleDownload}
                className="bg-gradient-to-r from-purple-500 to-pink-500 hover:from-purple-600 hover:to-pink-600 text-white font-semibold py-2 px-6 rounded-xl shadow-md transition-all duration-300"
              >
                Download Image
              </button>
            </div>
          )}
        </div>

        
      </div>
    </div>
  );
}
