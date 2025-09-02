#include <vector>
#include <iostream>
int partition(std::vector<int>& arr, int low, int high){
    int pivot= arr[high];
    int i = low-1;
    for(int j=low; j < high;j++){
        if(arr[j]<=pivot){
            i++;
            std::swap(arr[i], arr[j]);
        }
    }
    std::swap(arr[i+1],arr[high]);
    return i+1;
}
void quicksort(std::vector<int>& arr, int low, int high){
    if(low<high){
        int pivot = partition(arr, low,high);
        quicksort(arr,low,pivot-1);
        quicksort(arr,pivot+1,high);
    }
}

void quicksort_v2(std::vector<int>& arr, int low, int high){
    // Add base case to prevent infinite recursion
    if(low >= high){
        return;
    }
    
    int pivot = arr[high];

    int leftptr = low;
    int rightptr = high;
    while(leftptr< rightptr){
        while(arr[leftptr]<=pivot && leftptr<rightptr){
            leftptr++;
        }
        while(arr[rightptr]>=pivot && leftptr<rightptr){
            rightptr--;
        }
        int temp = arr[leftptr];
        arr[leftptr] = arr[rightptr];
        arr[rightptr] = temp;
    }
    int temp = arr[leftptr];
    arr[leftptr] = arr[high];
    arr[high] = temp;
    // partittion is done 
    quicksort_v2(arr,low,leftptr-1);
    quicksort_v2(arr,leftptr+1,high);
}
int main(){
    std::vector<int> arr = {10,7,8,9,1,5};
    int n = arr.size();
    quicksort_v2(arr,0,n-1);
    for(int i=0;i<n;i++){
        std::cout<<arr[i]<<" ";
    }
    return 0;
}