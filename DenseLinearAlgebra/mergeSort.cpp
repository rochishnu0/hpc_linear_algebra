#include <iostream>
#include <vector>
using namespace std;
void merge(vector<int>& inputArray, vector<int>& leftHalf, vector<int>& rightHalf){
    int leftSize= leftHalf.size();
    int rightSize = rightHalf.size();
    int i=0, j=0, k=0;
    while(i< leftSize && j < rightSize){
        if(leftHalf[i] <= rightHalf[j]){
            inputArray[k] =leftHalf[i];
            i++;
        }else{
            inputArray[k]=rightHalf[j];
            j++;
        }
        k++;
    }
    while(i<leftSize){
        inputArray[k] = leftHalf[i];
        i++;
        k++;
    }
    while(j<rightSize){
        inputArray[k] = rightHalf[j];
        j++;
        k++;
    }
}
void mergeSort(vector<int>& inputArray){
    int inputLength = inputArray.size();
    if(inputLength < 2){
        return;
    }
    int midIndex = inputLength/2;
    vector<int> leftHalf(midIndex);
    vector<int> rightHalf(inputLength - midIndex);
    for(int i=0; i<midIndex; i++){
        leftHalf[i] = inputArray[i];
    }
    for(int i=midIndex; i<inputLength; i++){
        rightHalf[i-midIndex] = inputArray[i];
    }
    mergeSort(leftHalf);
    mergeSort(rightHalf);
    merge(inputArray, leftHalf, rightHalf);
}
// write a main function to test the mergeSort
int main(){
    vector<int> inputArray = {3,7,4,8,6,2,1,5};
    mergeSort(inputArray);
    for(int i=0; i<inputArray.size(); i++){
        cout<<inputArray[i]<<" ";
    }
    cout <<endl;
    return 0;
}