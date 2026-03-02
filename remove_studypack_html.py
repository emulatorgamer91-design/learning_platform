#!/usr/bin/env python
"""Remove Study Pack from index.html"""

with open('index.html', 'r', encoding='utf-8') as f:
    content = f.read()

# 1. Remove StudyPackPanel component (lines 2730-3294 approximately)
marker1 = "      // --- Study Pack Panel ---\n      const StudyPackPanel = ({"
marker2 = "      // --- Export Dialog ---\n      const ExportDialog = ({"  # This comes after StudyPackPanel

if marker1 in content and marker2 in content:
    idx1 = content.find(marker1)
    idx2 = content.find(marker2)
    content = content[:idx1] + content[idx2:]
    print("Removed StudyPackPanel component")
else:
    print("Could not find StudyPackPanel markers")
    if marker1 in content:
        print("  - Found marker1")
    if marker2 in content:
        print("  - Found marker2")

# 2. Remove study pack state variables
old_state = '''        // Study Pack state
        const [showStudyPack, setShowStudyPack] = useState(false);
        const [studyPack, setStudyPack] = useState(null);
        const [studyPackSource, setStudyPackSource] = useState(null);
        const [isGeneratingStudyPack, setIsGeneratingStudyPack] =
          useState(false);
        const [studyPackError, setStudyPackError] = useState("");'''

if old_state in content:
    content = content.replace(old_state, '')
    print("Removed study pack state variables")
else:
    print("Could not find study pack state variables")

# 3. Remove autoGenerateStudyPack function call in handleTranscriptionComplete
old_call = '''                autoGenerateStudyPack(id);'''
if old_call in content:
    content = content.replace(old_call, '')
    print("Removed autoGenerateStudyPack call")
else:
    print("Could not find autoGenerateStudyPack call")

# 4. Remove setShowStudyPack(false) in resetUpload
old_reset = '''          setShowStudyPack(false);'''
if old_reset in content:
    content = content.replace(old_reset, '')
    print("Removed setShowStudyPack from reset")
else:
    print("Could not find setShowStudyPack in reset")

# 5. Remove autoGenerateStudyPack and handleGenerateStudyPack functions
marker1 = '''        // Auto-generate study pack with GLM 4.7 when transcript is first ready
        const autoGenerateStudyPack = async (targetJobId) => {'''
marker2 = '''        const handleGenerateStudyPack = async () => {'''
marker3 = '''            setIsGeneratingStudyPack(false);
          }
        };'''

# Find and remove both functions
if marker1 in content:
    idx1 = content.find(marker1)
    # Find the end of handleGenerateStudyPack
    idx3 = content.find(marker3, idx1)
    if idx3 != -1:
        idx3 += len(marker3)
        content = content[:idx1] + content[idx3:]
        print("Removed autoGenerateStudyPack and handleGenerateStudyPack functions")
    else:
        print("Could not find end of handleGenerateStudyPack")
else:
    print("Could not find autoGenerateStudyPack function")

# 6. Remove setStudyPack null in resetUpload part 2
old_reset2 = '''          setStudyPack(null);
          setStudyPackSource(null);
          setStudyPackError("");
          setShowStudyPack(false);'''

if old_reset2 in content:
    content = content.replace(old_reset2, '')
    print("Removed study pack reset variables")
else:
    print("Could not find study pack reset variables")

# 7. Remove study pack button from UI
old_button = '''                      onClick={() => {
                        setShowStudyPack(true);
                        if (!studyPack && !isGeneratingStudyPack) {
                          handleGenerateStudyPack();
                        }
                      }}
                      title={isGeneratingStudyPack ? "Preparing study pack..." : studyPack ? "Open study pack (ready)" : "Open study pack"}
                      style={{
                        padding: "10px 16px",
                        borderRadius: "10px",
                        border: "1px solid #e0e7ff",
                        backgroundColor: "#ffffff",
                        color: "#4f46e5",
                        cursor: "pointer",
                        fontSize: "13px",
                        display: "flex",
                        alignItems: "center",
                        gap: "8px",
                        fontWeight: 600,
                        boxShadow: "0 2px 4px rgba(0,0,0,0.05)",
                      }}
                    >
                      {isGeneratingStudyPack
                        ? <i className="fas fa-spinner fa-spin"></i>
                        : <i className="fas fa-graduation-cap"></i>}
                      Study Pack
                      {studyPack && !isGeneratingStudyPack && (
                        <i className="fas fa-check-circle" style={{ color: "#22c55e" }}></i>
                      )}
                    </button>'''

if old_button in content:
    content = content.replace(old_button, '')
    print("Removed study pack button")
else:
    print("Could not find study pack button")

# 8. Remove StudyPackPanel component usage
old_usage = '''            {/* Study Pack Panel */}
            <StudyPackPanel
              isOpen={showStudyPack}
              onClose={() => setShowStudyPack(false)}
              studyPack={studyPack}
              isLoading={isGeneratingStudyPack}
              error={studyPackError}
              source={studyPackSource}
              onGenerate={handleGenerateStudyPack}
            />'''

if old_usage in content:
    content = content.replace(old_usage, '')
    print("Removed StudyPackPanel usage")
else:
    print("Could not find StudyPackPanel usage")

# 9. Remove quizOverride related code (if any)
old_quiz = 'quizOverride || studyPack?.quiz || []'
if old_quiz in content:
    content = content.replace(old_quiz, 'quizOverride || []')
    print("Removed quizOverride reference")

# Write the file back
with open('index.html', 'w', encoding='utf-8') as f:
    f.write(content)

print("\nDone! Study Pack removed from index.html")
