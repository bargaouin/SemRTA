#if UNITY_EDITOR
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine.SceneManagement;

namespace SemRTAVirtual
{
    [InitializeOnLoad]
    public static class SemRTAEditor
    {
        static SemRTAEditor()
        {
            EditorApplication.delayCall += () => {
                if (!SessionState.GetBool("SemRTAOpened",false) && !EditorApplication.isPlayingOrWillChangePlaymode)
                {
                    SessionState.SetBool("SemRTAOpened",true);
                    // This is a new standalone project; never discard an edited scene.
                    if (!SceneManager.GetActiveScene().isDirty) Open();
                }
            };
        }
        [MenuItem("SemRTA/Open Virtual GoFa Lab")]
        public static void Open()
        {
            if (EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())
                EditorSceneManager.OpenScene("Assets/Scenes/SemRTA_Virtual.unity");
        }
    }
}
#endif
